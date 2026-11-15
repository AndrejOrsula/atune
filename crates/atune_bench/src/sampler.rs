//! The samplers the benchmark surface exposes behind a flag.
//!
//! Two tiers, deliberately kept apart:
//!
//! - **The gate kinds** ([`SamplerKind::ALL`]) — the uniform [`Random`]
//!   baseline, the quasi-random Sobol [`Qmc`], and the learning [`Tpe`]. This
//!   array *is* the gate matrix: the quality oracle iterates it and pins a
//!   golden curve against it, so it is a contract rather than a convenience.
//!   Adding a kind to it silently changes what the gate measures.
//! - **The frontier kinds** ([`SamplerKind::FRONTIER`]) — the facade
//!   samplers [`Gp`](SamplerKind::Gp) (GP-EI) and [`Cmaes`](SamplerKind::Cmaes),
//!   plus the rule-based [`Auto`](SamplerKind::Auto) picker. They exist so
//!   `atune-solver --sampler` can put the frontier work on an *external*
//!   benchmark's axes (kurobako, next to Optuna's own solvers), and they stay
//!   out of the in-tree gate on purpose: each already has a dedicated oracle
//!   with a differential and a regression bite (`tests/gp_oracle.rs`,
//!   `tests/cmaes_oracle.rs`), which pins far more than a curve in the gate
//!   matrix would, and [`Auto`](SamplerKind::Auto) is not a sampler at all —
//!   it is a *pick*, so it has no behaviour of its own to pin.
//!
//! Every kind is built with its default configuration; the point of the gate is
//! to guard *those* defaults, so [`SamplerKind`] deliberately exposes no knobs.
//! The sampler settings live apart, in [`SamplerConfig`] and [`OptIn`]: only
//! `atune-solver --opt-in`/`--opt-out` read them, to put each configuration on
//! an external benchmark next to its Optuna counterpart, and the in-tree gate
//! never does. Most settings are off by default; the
//! [promoted](OptIn::is_default) ones are on by default and `--opt-out` turns
//! them off, which reproduces the earlier default.
//!
//! # Why CARBS is not a kind
//!
//! [`Carbs`](atune::carbs::Carbs) is the one facade sampler deliberately left
//! out, and the omission is load-bearing rather than an oversight. CARBS is
//! *cost-aware*: it requires a two-objective study whose second declared
//! objective is a [`Minimize`](Direction::Minimize) **cost** dimension, and it
//! refuses any other shape in `infer_relative_space` instead of silently
//! optimizing the wrong thing. A kurobako problem reports a single objective
//! value and has no channel for a cost — the adapter does not even advertise the
//! `MULTI_OBJECTIVE` capability — so a `carbs` arm would return an error for
//! every single `ask`. Adding one needs a cost-carrying problem source, not a
//! new match arm here.
//!
//! # What `auto` can resolve to (including samplers with no kind of their own)
//!
//! [`Auto`](SamplerKind::Auto) is a *pick*, not a sampler, and its rule ladder
//! ([`atune::auto_sampler()`]) can land on samplers this enum does not name. Two
//! matter to anyone reading an `atune-auto` benchmark result:
//!
//! - **[`Grid`](atune_core::sampler::Grid)** (rule 3) for a finite space of at
//!   most 256 points that the declared budget can enumerate — and `Grid`
//!   **exhausts**. The kurobako adapter answers past that point with uniform
//!   `Random` rather than failing the run; see the
//!   [`kurobako`](crate::kurobako) module docs, *A search space that runs out*,
//!   for what the substitution means for the resulting number.
//! - **[`Nsga2`](atune_core::sampler::Nsga2)** (rule 1) for a multi-objective
//!   study. Unreachable through the kurobako adapter, whose sessions are
//!   single-objective by construction (the solver does not advertise
//!   `MULTI_OBJECTIVE`, so kurobako refuses to start such a study), but reachable
//!   through [`build_for`](SamplerKind::build_for) with a multi-direction
//!   argument.
//!
//! Rules 4–7 land on [`Qmc`], [`Tpe`], [`GpEi`] or [`Cmaes`], each of which does
//! have its own kind here.

use atune::auto_sampler::{AutoSamplerSettings, DEFAULT_GP_COST_BUDGET};
use atune::sampler::{Cmaes, GpEi};
use atune::space::SpacePolicy;
use atune_core::sampler::{Qmc, Random, Sampler, Tpe};
use atune_core::space::SpaceSchema;
use atune_core::study::{Budget, Direction};
use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;

/// The direction list a context-free [`build`](SamplerKind::build) assumes.
///
/// Single-objective minimization: what every surface in this crate runs
/// (the harness, the scheduler/PBT benches, and the kurobako adapter, whose
/// sessions are single-objective by construction because the solver does not
/// advertise the `MULTI_OBJECTIVE` capability).
const SINGLE_OBJECTIVE: &[Direction] = &[Direction::Minimize];

/// Which built-in sampler to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    /// Uniform independent sampling — the baseline every other sampler must beat.
    Random,
    /// The Sobol low-discrepancy (quasi-Monte-Carlo) sequence.
    Sobol,
    /// The Tree-structured Parzen Estimator, the learning sampler.
    Tpe,
    /// The in-house Gaussian-process sampler with the numerically stable
    /// logEI acquisition ([`GpEi`], the facade's `gp` feature).
    Gp,
    /// The in-house CMA-ES sampler ([`Cmaes`], the facade's `cmaes`
    /// feature) — the continuous specialist whose adapted covariance handles
    /// ill-conditioned, rotated valleys.
    Cmaes,
    /// The rule-based picker: the sampler [`atune::auto_sampler()`] chooses
    /// for the study's shape and budget.
    ///
    /// Not a sampler but a *decision*, so unlike every other kind it needs
    /// context — see [`build_for`](SamplerKind::build_for).
    ///
    /// # It can resolve to a sampler this enum does not name
    ///
    /// Rule 3 picks [`Grid`](atune_core::sampler::Grid) on a finite space of at
    /// most 256 points the declared budget can enumerate, and rule 1 picks
    /// [`Nsga2`](atune_core::sampler::Nsga2) on a multi-objective study (see the
    /// [module docs](self)). `Grid` is the consequential one: it reports
    /// [`SpaceExhausted`](atune_core::Error::SpaceExhausted) once it has handed
    /// out every point, which atune's own study loop treats as a normal stop but
    /// kurobako has no message for. The adapter therefore **substitutes uniform
    /// `Random` for the rest of that study** rather than fail the whole
    /// benchmark run, so an `atune-auto` score on a small finite domain can be a
    /// mixture of `auto`'s pick and random search — the
    /// [`kurobako`](crate::kurobako) module docs record the trade-off and the
    /// stderr line that announces it.
    Auto,
}

impl SamplerKind {
    /// The **gate** kinds, in a fixed order — the sampler-quality matrix.
    ///
    /// The quality oracle iterates exactly this array and the pinned TPE
    /// baseline golden is measured over it, so its contents are part of what
    /// the gate asserts. New kinds go in [`FRONTIER`](Self::FRONTIER), never
    /// here; use [`ALL_KINDS`](Self::ALL_KINDS) to iterate everything.
    pub const ALL: [Self; 3] = [Self::Random, Self::Sobol, Self::Tpe];

    /// The **frontier** kinds, in a fixed order — the facade arms reachable from
    /// `atune-solver --sampler` but outside the in-tree quality gate (see the
    /// [module docs](self) for why).
    pub const FRONTIER: [Self; 3] = [Self::Gp, Self::Cmaes, Self::Auto];

    /// Every kind, gate arms first then frontier arms — the exhaustive list, for
    /// a caller that wants all of them (label round-trips, CLI help, a
    /// construction smoke test).
    ///
    /// Deliberately *not* [`ALL`](Self::ALL): that array's contents are the
    /// gate's contract, and widening it would quietly change what the gate
    /// measures.
    pub const ALL_KINDS: [Self; 6] = [
        Self::Random,
        Self::Sobol,
        Self::Tpe,
        Self::Gp,
        Self::Cmaes,
        Self::Auto,
    ];

    /// The lowercase flag label (`random`, `sobol`, `tpe`, `gp`, `cmaes`,
    /// `auto`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Sobol => "sobol",
            Self::Tpe => "tpe",
            Self::Gp => "gp",
            Self::Cmaes => "cmaes",
            Self::Auto => "auto",
        }
    }

    /// Builds a fresh boxed sampler of this kind, without a study context.
    ///
    /// Every kind except [`Auto`](Self::Auto) is a fixed sampler, so this is the
    /// whole answer. [`Auto`](Self::Auto) *is* a function of the study's shape
    /// and budget, which this signature cannot supply; rather than invent a
    /// second rule ladder it asks [`atune::auto_sampler()`] about the degenerate
    /// study — an empty space, an unbounded budget — whose documented answer is
    /// uniform [`Random`]. Any caller that knows the space (the kurobako
    /// adapter does, from the problem's parameter domain) must use
    /// [`build_for`](Self::build_for) instead, or `auto` silently degrades to
    /// the baseline.
    #[must_use]
    pub fn build(self) -> Arc<dyn Sampler> {
        self.build_for(&SpaceSchema::new(), &Budget::new(), SINGLE_OBJECTIVE)
    }

    /// Builds a fresh boxed sampler of this kind for a study of this shape.
    ///
    /// Only [`Auto`](Self::Auto) reads the arguments — it is exactly
    /// [`atune::auto_sampler()`], whose pick is a pure function of
    /// `(space, budget, directions)` with no RNG or ambient state
    /// (`docs/concepts/determinism.md`). Every other kind names its sampler
    /// outright and ignores them, so passing an approximate budget costs
    /// nothing except an `auto` pick.
    #[must_use]
    pub fn build_for(
        self,
        space: &SpaceSchema,
        budget: &Budget,
        directions: &[Direction],
    ) -> Arc<dyn Sampler> {
        match self {
            Self::Random => Arc::new(Random::new()),
            Self::Sobol => Arc::new(Qmc::new()),
            Self::Tpe => Arc::new(Tpe::new()),
            Self::Gp => Arc::new(GpEi::new()),
            Self::Cmaes => Arc::new(Cmaes::new()),
            // The bench harness never carries a growth policy, and `auto`
            // with an empty one is exactly the historical ladder; the sole
            // fallible arm (multi-objective under a policy) is therefore
            // unreachable, closed with the robust default rather than a
            // panic.
            Self::Auto => atune::auto_sampler(space, budget, directions, &SpacePolicy::new())
                .unwrap_or_else(|_| Arc::new(Tpe::new())),
        }
    }
}

/// Parses a flag label, accepting `qmc` as an alias of `sobol`; the error is
/// the unrecognized label, so a caller can report it.
impl FromStr for SamplerKind {
    type Err = String;

    fn from_str(label: &str) -> Result<Self, String> {
        match label {
            "random" => Ok(Self::Random),
            "sobol" | "qmc" => Ok(Self::Sobol),
            "tpe" => Ok(Self::Tpe),
            "gp" => Ok(Self::Gp),
            "cmaes" => Ok(Self::Cmaes),
            "auto" => Ok(Self::Auto),
            other => Err(other.to_owned()),
        }
    }
}

/// One sampler setting an external benchmark arm can switch on or off.
///
/// Most settings are **off by default** in the sampler itself;
/// the [promoted](Self::is_default) ones
/// are **on by default**. [`SamplerKind::build_for`] builds the sampler's own
/// default; a [`SamplerConfig`] carries departures from it explicitly, so
/// `atune-solver --opt-in` and `--opt-out` can put each configuration next to
/// its Optuna counterpart. Only the single-objective,
/// sequential settings are here: kurobako studies are single-objective and the
/// adapter does not advertise `CONCURRENT`, so TPE's HSSP split and GP-EI's
/// pending, constrained and multi-objective acquisitions would be inert, and
/// CMA-ES warm start has no source study to start from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OptIn {
    /// [`Tpe::with_log_scoring`]: mixtures summed with `logsumexp`.
    LogScoring,
    /// [`Tpe::with_multivariate`]: one mixture of product kernels per group
    /// (Optuna `TPESampler(multivariate=True)`).
    Multivariate,
    /// [`Tpe::with_discrete_kernels`]: grid-cell mass for integer and stepped
    /// values, Aitchison–Aitken kernels for categoricals.
    DiscreteKernels,
    /// [`Tpe::with_linear_split`]: the good set is `min(ceil(0.1·n), 25)`
    /// (Optuna `TPESampler`'s default `gamma`).
    LinearSplit,
    /// [`Tpe::with_optuna_bandwidth`]: Optuna's per-estimator numeric
    /// bandwidths (gaps among each estimator's observations, magic clip).
    OptunaBandwidth,
    /// [`Tpe::with_sharpening`]: twice the candidates, half from a sharpened
    /// good-set mixture, scored by the sharpened ratio (atune's own).
    Sharpening,
    /// [`Qmc::with_scramble`], seeded by the study seed (Optuna
    /// `QMCSampler(scramble=True, seed=seed)`).
    Scramble,
    /// [`Qmc::new_with_halton`]: the Halton sequence instead of Sobol (Optuna
    /// `QMCSampler(qmc_type="halton")`).
    Halton,
    /// [`Qmc::with_schema_order`]: assign QMC dimensions by declaration order.
    SchemaOrder,
    /// [`GpEi::with_ard`]: one Matérn-5/2 lengthscale per dimension, by MAP.
    Ard,
    /// [`GpEi::with_optuna_search`]: Optuna-style startup and acquisition search.
    OptunaSearch,
    /// [`GpEi::with_mixed_space`]: Hamming distance on categorical axes and
    /// exhaustive refinement of small discrete axes.
    MixedSpace,
    /// [`Cmaes::with_active`]: negative recombination weights.
    Active,
    /// [`Cmaes::with_separable`]: sep-CMA-ES (Optuna `use_separable_cma=True`).
    Separable,
    /// [`Cmaes::with_optuna_init`]: Optuna's startup, sigma, and `SepCMA` resampling.
    OptunaInit,
    /// [`Cmaes::with_margin`]: CMA-ES with Margin (Optuna `with_margin=True`).
    Margin,
    /// [`AutoSamplerSettings::with_gp_cost_budget`]: route `auto`'s GP-EI pick
    /// to TPE once the per-ask cost estimate exceeds the budget
    /// ([`DEFAULT_GP_COST_BUDGET`] unless an explicit value is given).
    GpCostBudget,
}

impl OptIn {
    /// Every setting, grouped by the sampler kind it applies to.
    pub const ALL: [Self; 17] = [
        Self::LogScoring,
        Self::Multivariate,
        Self::DiscreteKernels,
        Self::LinearSplit,
        Self::OptunaBandwidth,
        Self::Sharpening,
        Self::Scramble,
        Self::Halton,
        Self::SchemaOrder,
        Self::Ard,
        Self::OptunaSearch,
        Self::MixedSpace,
        Self::Active,
        Self::Separable,
        Self::OptunaInit,
        Self::Margin,
        Self::GpCostBudget,
    ];

    /// The flag label (`log-scoring`, `multivariate`, …), named after the
    /// sampler's builder method.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LogScoring => "log-scoring",
            Self::Multivariate => "multivariate",
            Self::DiscreteKernels => "discrete-kernels",
            Self::LinearSplit => "linear-split",
            Self::OptunaBandwidth => "optuna-bandwidth",
            Self::Sharpening => "sharpening",
            Self::Scramble => "scramble",
            Self::Halton => "halton",
            Self::SchemaOrder => "schema-order",
            Self::Ard => "ard",
            Self::OptunaSearch => "optuna-search",
            Self::MixedSpace => "mixed-space",
            Self::Active => "active",
            Self::Separable => "separable",
            Self::OptunaInit => "optuna-init",
            Self::Margin => "margin",
            Self::GpCostBudget => "gp-cost-budget",
        }
    }

    /// The sampler kind this setting belongs to.
    #[must_use]
    pub const fn kind(self) -> SamplerKind {
        match self {
            Self::LogScoring
            | Self::Multivariate
            | Self::DiscreteKernels
            | Self::LinearSplit
            | Self::OptunaBandwidth
            | Self::Sharpening => SamplerKind::Tpe,
            Self::Scramble | Self::Halton | Self::SchemaOrder => SamplerKind::Sobol,
            Self::Ard | Self::OptunaSearch | Self::MixedSpace => SamplerKind::Gp,
            Self::Active | Self::Separable | Self::OptunaInit | Self::Margin => SamplerKind::Cmaes,
            Self::GpCostBudget => SamplerKind::Auto,
        }
    }

    /// Whether the sampler turns this setting on by default: the six
    /// TPE parity settings, QMC schema order, GP-EI's Optuna search, and
    /// CMA-ES Optuna initialization. Only these accept `--opt-out`, and an
    /// `--opt-in` of one is a no-op.
    #[must_use]
    pub const fn is_default(self) -> bool {
        matches!(
            self,
            Self::LogScoring
                | Self::Multivariate
                | Self::DiscreteKernels
                | Self::LinearSplit
                | Self::OptunaBandwidth
                | Self::Sharpening
                | Self::SchemaOrder
                | Self::OptunaSearch
                | Self::OptunaInit
        )
    }
}

/// Parses a flag label; the error is a message listing every accepted label.
impl FromStr for OptIn {
    type Err = String;

    fn from_str(label: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|opt| opt.label() == label)
            .ok_or_else(|| {
                let known: Vec<&str> = Self::ALL.iter().map(|opt| opt.label()).collect();
                format!("unknown opt-in `{label}` (want {})", known.join("|"))
            })
    }
}

/// A sampler kind plus the settings it departs from its default with.
///
/// [`SamplerConfig::new`] carries none, and then
/// [`build_for`](SamplerConfig::build_for) is exactly
/// [`SamplerKind::build_for`], so a recipe without opt-ins or opt-outs keeps
/// its seeded output bit for bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerConfig {
    /// The sampler kind.
    kind: SamplerKind,
    /// The off-by-default settings switched on, each of which applies to
    /// `kind`.
    opt_ins: BTreeSet<OptIn>,
    /// The [on-by-default](OptIn::is_default) settings switched off, each of
    /// which applies to `kind`.
    opt_outs: BTreeSet<OptIn>,
    /// An explicit routing budget for [`OptIn::GpCostBudget`], or `None` for
    /// [`DEFAULT_GP_COST_BUDGET`].
    gp_cost_budget: Option<u64>,
}

impl SamplerConfig {
    /// `kind` with its sampler's default settings.
    #[must_use]
    pub const fn new(kind: SamplerKind) -> Self {
        Self {
            kind,
            opt_ins: BTreeSet::new(),
            opt_outs: BTreeSet::new(),
            gp_cost_budget: None,
        }
    }

    /// Switches `opt_in` on. Repeating a setting is a no-op, and so is a
    /// setting the sampler [already turns on](OptIn::is_default): it is not
    /// recorded, so the configuration stays the default.
    ///
    /// # Errors
    ///
    /// When `opt_in` belongs to another sampler kind, when it was also opted
    /// out, or when the combination is one the sampler refuses (CMA-ES
    /// `separable` with `margin`, as in Optuna).
    pub fn with_opt_in(mut self, opt_in: OptIn) -> Result<Self, String> {
        self.check_kind("opt-in", opt_in)?;
        if self.opt_outs.contains(&opt_in) {
            return Err(Self::conflict(opt_in));
        }
        if !opt_in.is_default() {
            self.opt_ins.insert(opt_in);
        }
        if self.kind == SamplerKind::Cmaes {
            self.cmaes()?;
        }
        Ok(self)
    }

    /// Switches the [on-by-default](OptIn::is_default) setting `opt_out` off,
    /// restoring that part of the sampler's earlier default. Repeating a
    /// setting is a no-op.
    ///
    /// # Errors
    ///
    /// When `opt_out` belongs to another sampler kind or is off by default
    /// already, or when the combination is one the sampler refuses. (An
    /// earlier `--opt-in` of the same setting recorded nothing, so this call
    /// cannot see it; [`SolverArgs::parse`](crate::kurobako::SolverArgs::parse)
    /// refuses that pair from the command line.)
    pub fn with_opt_out(mut self, opt_out: OptIn) -> Result<Self, String> {
        self.check_kind("opt-out", opt_out)?;
        if !opt_out.is_default() {
            let promoted: Vec<&str> = OptIn::ALL
                .iter()
                .filter(|opt| opt.is_default() && opt.kind() == self.kind)
                .map(|opt| opt.label())
                .collect();
            let want = if promoted.is_empty() {
                format!("--sampler {} has none", self.kind.label())
            } else {
                format!("want {}", promoted.join("|"))
            };
            return Err(format!(
                "opt-out `{}` is already off by default; only an on-by-default setting \
                 can be opted out ({want})",
                opt_out.label()
            ));
        }
        self.opt_outs.insert(opt_out);
        if self.kind == SamplerKind::Cmaes {
            self.cmaes()?;
        }
        Ok(self)
    }

    /// Refuses a setting of another sampler kind.
    fn check_kind(&self, flag: &str, setting: OptIn) -> Result<(), String> {
        if setting.kind() == self.kind {
            return Ok(());
        }
        Err(format!(
            "{flag} `{}` applies to --sampler {}, not --sampler {}",
            setting.label(),
            setting.kind().label(),
            self.kind.label()
        ))
    }

    /// The message for a setting both opted in and out.
    #[must_use]
    pub fn conflict(setting: OptIn) -> String {
        format!(
            "`{}` is given to both --opt-in and --opt-out",
            setting.label()
        )
    }

    /// Switches [`OptIn::GpCostBudget`] on with an explicit per-ask budget in
    /// [`atune::auto_sampler::gp_ask_cost`] units.
    ///
    /// # Errors
    ///
    /// When the kind is not [`SamplerKind::Auto`].
    pub fn with_gp_cost_budget(self, budget: u64) -> Result<Self, String> {
        let mut config = self.with_opt_in(OptIn::GpCostBudget)?;
        config.gp_cost_budget = Some(budget);
        Ok(config)
    }

    /// The sampler kind.
    #[must_use]
    pub const fn kind(&self) -> SamplerKind {
        self.kind
    }

    /// The off-by-default settings switched on, in [`OptIn::ALL`] order.
    pub fn opt_ins(&self) -> impl Iterator<Item = OptIn> + '_ {
        self.opt_ins.iter().copied()
    }

    /// The on-by-default settings switched off, in [`OptIn::ALL`] order.
    pub fn opt_outs(&self) -> impl Iterator<Item = OptIn> + '_ {
        self.opt_outs.iter().copied()
    }

    /// Whether `setting` is on in the configured sampler: opted in, or on by
    /// default and not opted out.
    #[must_use]
    pub fn has(&self, setting: OptIn) -> bool {
        self.opt_ins.contains(&setting)
            || (setting.is_default()
                && setting.kind() == self.kind
                && !self.opt_outs.contains(&setting))
    }

    /// The opt-out labels joined by `,`, or `None` when there are none.
    #[must_use]
    pub fn opt_out_label(&self) -> Option<String> {
        if self.opt_outs.is_empty() {
            return None;
        }
        let labels: Vec<&str> = self.opt_outs().map(OptIn::label).collect();
        Some(labels.join(","))
    }

    /// The opt-in labels joined by `,`, or `None` when there are none; with an
    /// explicit routing budget, `gp-cost-budget=<n>`.
    #[must_use]
    pub fn opt_in_label(&self) -> Option<String> {
        if self.opt_ins.is_empty() {
            return None;
        }
        let labels: Vec<String> = self
            .opt_ins()
            .map(|opt| match (opt, self.gp_cost_budget) {
                (OptIn::GpCostBudget, Some(budget)) => format!("{}={budget}", opt.label()),
                _ => opt.label().to_owned(),
            })
            .collect();
        Some(labels.join(","))
    }

    /// The configured TPE (meaningful for [`SamplerKind::Tpe`]).
    #[must_use]
    pub fn tpe(&self) -> Tpe {
        Tpe::new()
            .with_log_scoring(self.has(OptIn::LogScoring))
            .with_multivariate(self.has(OptIn::Multivariate))
            .with_discrete_kernels(self.has(OptIn::DiscreteKernels))
            .with_linear_split(self.has(OptIn::LinearSplit))
            .with_optuna_bandwidth(self.has(OptIn::OptunaBandwidth))
            .with_sharpening(self.has(OptIn::Sharpening))
    }

    /// The configured QMC sampler for a study seeded `seed` (meaningful for
    /// [`SamplerKind::Sobol`]); `seed` is read only by `scramble`.
    #[must_use]
    pub fn qmc(&self, seed: u64) -> Qmc {
        let qmc = if self.has(OptIn::Halton) {
            Qmc::new_with_halton()
        } else {
            Qmc::new()
        }
        .with_schema_order(self.has(OptIn::SchemaOrder));
        if self.has(OptIn::Scramble) {
            qmc.with_scramble(seed)
        } else {
            qmc
        }
    }

    /// The configured GP-EI (meaningful for [`SamplerKind::Gp`]).
    #[must_use]
    pub fn gp(&self) -> GpEi {
        GpEi::new()
            .with_ard(self.has(OptIn::Ard))
            .with_optuna_search(self.has(OptIn::OptunaSearch))
            .with_mixed_space(self.has(OptIn::MixedSpace))
    }

    /// A fresh configured CMA-ES (meaningful for [`SamplerKind::Cmaes`]).
    ///
    /// # Errors
    ///
    /// The sampler's refusal of `separable` with `margin`.
    pub fn cmaes(&self) -> Result<Cmaes, String> {
        Cmaes::new()
            .with_optuna_init(self.has(OptIn::OptunaInit))
            .with_active(self.has(OptIn::Active))
            .with_separable(self.has(OptIn::Separable))
            .and_then(|cmaes| cmaes.with_margin(self.has(OptIn::Margin)))
            .map_err(|e| e.to_string())
    }

    /// The configured `auto` settings (meaningful for [`SamplerKind::Auto`]).
    #[must_use]
    pub fn auto_settings(&self) -> AutoSamplerSettings {
        if self.has(OptIn::GpCostBudget) {
            AutoSamplerSettings::new()
                .with_gp_cost_budget(self.gp_cost_budget.unwrap_or(DEFAULT_GP_COST_BUDGET))
        } else {
            AutoSamplerSettings::new()
        }
    }

    /// Builds a fresh sampler for a study of this shape seeded `seed`.
    ///
    /// Without opt-ins or opt-outs this is [`SamplerKind::build_for`] itself,
    /// so the default path cannot drift. `seed` is read only by `scramble`.
    ///
    /// # Errors
    ///
    /// The CMA-ES refusal [`cmaes`](Self::cmaes) reports, which
    /// [`with_opt_in`](Self::with_opt_in) already rejects up front.
    pub fn build_for(
        &self,
        space: &SpaceSchema,
        budget: &Budget,
        directions: &[Direction],
        seed: u64,
    ) -> Result<Arc<dyn Sampler>, String> {
        if self.opt_ins.is_empty() && self.opt_outs.is_empty() {
            return Ok(self.kind.build_for(space, budget, directions));
        }
        Ok(match self.kind {
            SamplerKind::Random => Arc::new(Random::new()),
            SamplerKind::Sobol => Arc::new(self.qmc(seed)),
            SamplerKind::Tpe => Arc::new(self.tpe()),
            SamplerKind::Gp => Arc::new(self.gp()),
            SamplerKind::Cmaes => Arc::new(self.cmaes()?),
            // As in `SamplerKind::build_for`: the bench harness carries no
            // growth policy, so the fallible arm is unreachable.
            #[expect(
                clippy::absolute_paths,
                reason = "`auto_sampler` names both the module and its lifted entry point"
            )]
            SamplerKind::Auto => atune::auto_sampler::auto_sampler_with(
                space,
                budget,
                directions,
                &SpacePolicy::new(),
                &self.auto_settings(),
            )
            .unwrap_or_else(|_| Arc::new(Tpe::new())),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{OptIn, SINGLE_OBJECTIVE, SamplerConfig, SamplerKind};
    use crate::harness;
    use crate::problem::Problem;
    use atune_core::id::StudyId;
    use atune_core::sampler::Sampler;
    use atune_core::space::{Assignment, SpaceSchema};
    use atune_core::study::{Budget, StudyView};
    use atune_core::trial::TrialState;

    /// How many variants [`SamplerKind`] has, stated where
    /// [`index_in_all_kinds`] is — so the two facts about the enum that the
    /// hand-written [`SamplerKind::ALL_KINDS`] cannot state about itself sit
    /// together and are updated together.
    const VARIANTS: usize = 6;

    /// Where a variant sits in [`SamplerKind::ALL_KINDS`], stated as an
    /// **exhaustive** `match`.
    ///
    /// `ALL_KINDS` is an array literal, so a variant added to
    /// [`label`](SamplerKind::label) and [`from_str`](SamplerKind::from_str) but
    /// forgotten there would escape the round-trip test, the CLI help and the
    /// tier partition with nothing red. Adding a variant makes this `match`
    /// non-exhaustive and **stops the build**; the only completion that compiles
    /// is a new index, and if that index is the array's length then
    /// [`all_kinds_lists_every_variant`] fails until the array (and `VARIANTS`)
    /// grow with it.
    ///
    /// It is a forcing function, not a proof: Rust cannot enumerate an enum
    /// without a derive, and this crate takes no proc-macro dependency for a
    /// six-variant flag. What it guarantees on its own is that the array is a
    /// duplicate-free, correctly ordered prefix of the variant set; what it
    /// *forces* is that a new variant cannot be added in silence.
    const fn index_in_all_kinds(kind: SamplerKind) -> usize {
        match kind {
            SamplerKind::Random => 0,
            SamplerKind::Sobol => 1,
            SamplerKind::Tpe => 2,
            SamplerKind::Gp => 3,
            SamplerKind::Cmaes => 4,
            SamplerKind::Auto => 5,
        }
    }

    #[test]
    fn labels_round_trip_and_qmc_is_an_alias() {
        for kind in SamplerKind::ALL_KINDS {
            assert_eq!(kind.label().parse::<SamplerKind>().unwrap(), kind);
        }
        assert_eq!("qmc".parse::<SamplerKind>().unwrap(), SamplerKind::Sobol);
        "nope"
            .parse::<SamplerKind>()
            .expect_err("unknown sampler label is rejected");
    }

    /// [`SamplerKind::ALL_KINDS`] holds every variant, exactly once, in the
    /// order [`index_in_all_kinds`] names.
    ///
    /// The position map being the identity makes the array duplicate-free and
    /// correctly ordered; the length check against [`VARIANTS`] is what a newly
    /// added variant trips over.
    #[test]
    fn all_kinds_lists_every_variant() {
        for (index, kind) in SamplerKind::ALL_KINDS.into_iter().enumerate() {
            assert_eq!(
                index_in_all_kinds(kind),
                index,
                "{kind:?} is at ALL_KINDS[{index}] but is named as index {}",
                index_in_all_kinds(kind)
            );
        }
        assert_eq!(
            SamplerKind::ALL_KINDS.len(),
            VARIANTS,
            "ALL_KINDS does not list every variant of the enum"
        );
    }

    /// Opt-in labels round-trip, are unique, and each names a kind whose
    /// configuration accepts it and builds.
    #[test]
    fn opt_in_labels_round_trip_and_build_for_their_kind() {
        let problem = Problem::new_with_shifted_sphere(2);
        let space = problem.schema().unwrap();
        for (index, opt_in) in OptIn::ALL.into_iter().enumerate() {
            assert_eq!(opt_in.label().parse::<OptIn>().unwrap(), opt_in);
            assert!(
                !OptIn::ALL[..index]
                    .iter()
                    .any(|seen| seen.label() == opt_in.label()),
                "duplicate label {}",
                opt_in.label()
            );
            let config = SamplerConfig::new(opt_in.kind())
                .with_opt_in(opt_in)
                .unwrap();
            let sampler = config
                .build_for(&space, &Budget::new_with_trials(16), SINGLE_OBJECTIVE, 5)
                .unwrap();
            assert_eq!(suggested_points(&*sampler, &problem, 5, 16).len(), 16);
        }
        assert!(
            "nope"
                .parse::<OptIn>()
                .unwrap_err()
                .contains("log-scoring|")
        );
    }

    /// Opting out of every promoted setting of a kind draws exactly the
    /// earlier default sampler (each setting's `with_*(false)` builder), and
    /// an opt-in of a promoted setting leaves the configuration the default.
    #[test]
    fn opting_out_of_the_promoted_settings_draws_the_earlier_default() {
        use atune::sampler::{Cmaes, GpEi};
        use atune_core::sampler::{Qmc, Sampler, Tpe};
        use std::sync::Arc;

        let problem = Problem::new_with_shifted_sphere(2);
        let space = problem.schema().unwrap();
        let budget = Budget::new_with_trials(24);
        let earlier: [(SamplerKind, Arc<dyn Sampler>); 4] = [
            (
                SamplerKind::Tpe,
                Arc::new(
                    Tpe::new()
                        .with_log_scoring(false)
                        .with_multivariate(false)
                        .with_discrete_kernels(false)
                        .with_linear_split(false)
                        .with_optuna_bandwidth(false)
                        .with_sharpening(false),
                ),
            ),
            (
                SamplerKind::Sobol,
                Arc::new(Qmc::new().with_schema_order(false)),
            ),
            (
                SamplerKind::Gp,
                Arc::new(GpEi::new().with_optuna_search(false)),
            ),
            (
                SamplerKind::Cmaes,
                Arc::new(Cmaes::new().with_optuna_init(false)),
            ),
        ];
        for (kind, legacy) in earlier {
            let promoted: Vec<OptIn> = OptIn::ALL
                .into_iter()
                .filter(|opt| opt.is_default() && opt.kind() == kind)
                .collect();
            assert!(!promoted.is_empty(), "{kind:?}");
            let mut opted_in = SamplerConfig::new(kind);
            let mut opted_out = SamplerConfig::new(kind);
            for opt in &promoted {
                assert!(opted_out.has(*opt), "{opt:?} is on by default");
                opted_in = opted_in.with_opt_in(*opt).unwrap();
                opted_out = opted_out.with_opt_out(*opt).unwrap();
                assert!(!opted_out.has(*opt), "{opt:?} opted out");
            }
            assert_eq!(opted_in, SamplerConfig::new(kind), "{kind:?}");
            assert_eq!(opted_out.opt_outs().collect::<Vec<_>>(), promoted);
            let configured = opted_out
                .build_for(&space, &budget, SINGLE_OBJECTIVE, 11)
                .unwrap();
            let points = suggested_points(&*configured, &problem, 11, 24);
            assert_eq!(
                points,
                suggested_points(&*legacy, &problem, 11, 24),
                "{kind:?}"
            );
            // Sorted names and definition order coincide for `x0`, `x1`, so
            // the QMC opt-out is observable only on a permuted domain (the
            // kurobako adapter tests cover it).
            if kind != SamplerKind::Sobol {
                let bare = kind.build_for(&space, &budget, SINGLE_OBJECTIVE);
                assert_ne!(
                    points,
                    suggested_points(&*bare, &problem, 11, 24),
                    "{kind:?}: the opt-outs must leave the default"
                );
            }
        }
        // Only promoted settings can be opted out, and never both ways.
        for opt in OptIn::ALL {
            let config = SamplerConfig::new(opt.kind());
            if opt.is_default() {
                let out = config.clone().with_opt_out(opt).unwrap();
                assert!(out.with_opt_in(opt).unwrap_err().contains("both"));
                let in_then_out = config.with_opt_in(opt).unwrap().with_opt_out(opt);
                in_then_out.unwrap_or_else(|error| {
                    panic!("{opt:?}: a no-op opt-in records nothing: {error}");
                });
            } else {
                let err = config.clone().with_opt_out(opt).unwrap_err();
                assert!(err.contains("already off by default"), "{opt:?}: {err}");
                let on = config.with_opt_in(opt).unwrap();
                assert!(on.has(opt));
            }
        }
    }

    /// A configuration without opt-ins draws exactly what the bare kind draws,
    /// for every kind: the default solver path is the historical one.
    #[test]
    fn an_empty_config_draws_the_kind_default() {
        let problem = Problem::new_with_shifted_sphere(2);
        let space = problem.schema().unwrap();
        let budget = Budget::new_with_trials(24);
        for kind in SamplerKind::ALL_KINDS {
            let configured = SamplerConfig::new(kind)
                .build_for(&space, &budget, SINGLE_OBJECTIVE, 11)
                .unwrap();
            let bare = kind.build_for(&space, &budget, SINGLE_OBJECTIVE);
            assert_eq!(
                suggested_points(&*configured, &problem, 11, 24),
                suggested_points(&*bare, &problem, 11, 24),
                "{kind:?}"
            );
        }
    }

    #[test]
    fn every_kind_builds_a_usable_sampler() {
        for kind in SamplerKind::ALL_KINDS {
            // Object-safe construction is all we assert here; behaviour is the
            // harness's job.
            let _sampler = kind.build();
            let _contextual = kind.build_for(
                &SpaceSchema::new(),
                &Budget::new_with_trials(64),
                SINGLE_OBJECTIVE,
            );
        }
    }

    /// The gate matrix is the first three kinds of the exhaustive list, and the
    /// frontier arms are the rest — i.e. the split is a partition, not two
    /// overlapping hand-maintained lists.
    #[test]
    fn the_gate_matrix_and_the_frontier_partition_every_kind() {
        assert_eq!(
            SamplerKind::ALL,
            [
                SamplerKind::ALL_KINDS[0],
                SamplerKind::ALL_KINDS[1],
                SamplerKind::ALL_KINDS[2]
            ]
        );
        assert_eq!(
            SamplerKind::FRONTIER,
            [
                SamplerKind::ALL_KINDS[3],
                SamplerKind::ALL_KINDS[4],
                SamplerKind::ALL_KINDS[5]
            ]
        );
        for kind in SamplerKind::ALL {
            assert!(
                !SamplerKind::FRONTIER.contains(&kind),
                "{kind:?} is in both tiers"
            );
        }
    }

    /// The **points** a sampler suggests on `problem`, in trial order.
    ///
    /// [`optimize`](crate::harness::optimize) returns the best-so-far curve,
    /// which is a lossy view of a sampler's decisions — a curve saturates, and
    /// two different searches then look identical. The identity a "which sampler
    /// did `auto` pick" test needs is the decision sequence itself, so this
    /// drives the same seam `optimize` does (`suggest` → evaluate → `record`)
    /// and keeps the assignments instead of the running minimum.
    fn suggested_points(
        sampler: &dyn Sampler,
        problem: &Problem,
        seed: u64,
        budget: usize,
    ) -> Vec<Assignment> {
        let schema = problem.schema().unwrap();
        let mut view = StudyView::new(
            StudyId::new(0),
            SINGLE_OBJECTIVE.to_vec(),
            Some(schema.clone()),
        );
        let mut points = Vec::with_capacity(budget);
        for n in 0..budget {
            let number = n as u64;
            let params = harness::suggest(sampler, &view, seed, number).unwrap();
            let value = problem.eval(&params);
            harness::record(
                &mut view,
                &schema,
                number,
                params.clone(),
                TrialState::Complete,
                Some(value),
            );
            points.push(params);
        }
        points
    }

    /// `Auto` really consults the space *and* the budget it is handed: the same
    /// 2-D continuous space picks a different sampler at a starved budget than
    /// at a model-sized one, and each pick is proved by a **behavioural** match
    /// — an identical decision sequence to the sampler it should have chosen,
    /// which a wrong pick cannot produce.
    ///
    /// This is what makes `atune-solver --budget` load-bearing rather than
    /// decorative: kurobako never transmits its budget, so that flag is the only
    /// input this rule can read.
    ///
    /// # Why the fixture and the comparison are what they are
    ///
    /// Both are deliberate, and the earlier version of this test got both wrong
    /// in the way `docs/project/contributing.md#numerical-validation` warns about:
    ///
    /// - **`shifted_sphere`, never `sphere`.** The centered sphere's optimum is
    ///   *exactly* Sobol point #1, so every QMC-warmed sampler reaches `f = 0`
    ///   at trial 1 and every best-so-far curve is bit-identical from there on.
    ///   Measured on the old fixture: the Sobol and GP curves compared **equal**
    ///   at both budgets while the underlying points differed — the assertions
    ///   held no matter which sampler `Auto` returned.
    /// - **Points, not curves.** A best-so-far curve is a running minimum, so it
    ///   can agree between two genuinely different searches even off-grid. The
    ///   suggestions cannot.
    /// - **Both picks run for the same number of trials.** The declared budget
    ///   (what `auto` reads) is varied; the trials actually run are held at
    ///   [`TRIALS`], so `assert_ne!` between the two picks compares two
    ///   samplers rather than two array lengths.
    ///
    /// Verified to bite by applying each mutation and re-running: `Auto =>
    /// Arc::new(Qmc::new())` fails the ample arm (`an ample budget on a 2-D
    /// space must pick GP-EI`), `Auto => Arc::new(GpEi::new())` fails the
    /// starved arm (`a starved budget must pick Sobol/QMC`). Under the old
    /// centered-sphere curve comparison, **both** mutations passed.
    #[test]
    fn auto_reads_the_space_and_the_budget_it_is_given() {
        /// The declared budget rule 4 reads as "no history model can be fitted"
        /// (fewer than 8 trials).
        const STARVED: u64 = 6;
        /// A declared budget comfortably above the `4·dim` floor rule 6 asks of
        /// a GP.
        const AMPLE: u64 = 24;
        /// Trials actually run, the same for every arm — past GP-EI's warmup
        /// floor (`max(5, 2·dim) = 5` here) so the fitted model, not the shared
        /// space-filling warmup, is what the comparison sees.
        const TRIALS: usize = 24;

        // Off-grid: the optimum must not sit on a Sobol node (see the test docs).
        let problem = Problem::new_with_shifted_sphere(2);
        let space = problem.schema().unwrap();

        // Rule 4: fewer than 8 trials cannot fit a history model, so a
        // space-filling QMC design wins.
        let starved_pick = SamplerKind::Auto.build_for(
            &space,
            &Budget::new_with_trials(STARVED),
            SINGLE_OBJECTIVE,
        );
        let starved = suggested_points(&*starved_pick, &problem, 0, TRIALS);
        let sobol = suggested_points(&*SamplerKind::Sobol.build(), &problem, 0, TRIALS);
        assert_eq!(starved, sobol, "a starved budget must pick Sobol/QMC");

        // Rule 6: a low-dimensional all-continuous space with a model-sized
        // budget picks GP-EI (the `gp` feature is on for this crate).
        let ample_pick =
            SamplerKind::Auto.build_for(&space, &Budget::new_with_trials(AMPLE), SINGLE_OBJECTIVE);
        let ample = suggested_points(&*ample_pick, &problem, 0, TRIALS);
        let gp = suggested_points(&*SamplerKind::Gp.build(), &problem, 0, TRIALS);
        assert_eq!(ample, gp, "an ample budget on a 2-D space must pick GP-EI");

        // The two picks are distinguishable from *each other*, not merely from
        // Random: a comparison against the baseline would pass for any pair of
        // non-baseline samplers, including a pair that is really one sampler.
        assert_ne!(
            starved, ample,
            "the declared budget must change which sampler `auto` returns"
        );
    }
}
