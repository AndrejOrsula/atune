//! `AutoSampler`: a rule-based sampler pick from a study's shape and budget.
//!
//! [`auto_sampler`] answers "which built-in sampler should this study use?"
//! from three cheap, static inputs — the [`SpaceSchema`], the [`Budget`] and
//! the objective [`Direction`]s — with **no meta-learning, no ambient state and
//! no RNG**: the same inputs always yield the same pick (the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! It is **opt-in by construction**:
//! the [`StudyBuilder`](crate::study::StudyBuilder) default stays
//! [`Random`], so a caller that ignores this helper
//! regresses nothing. Pass the returned `Arc<dyn Sampler>` to
//! [`StudyBuilder::sampler`](crate::study::StudyBuilder).
//!
//! # The rule ladder
//!
//! The first matching rule wins, top to bottom:
//!
//! 1. **Multi-objective** (`directions.len() > 1`) → [`Nsga2`]
//!    — the default front-ranking built-in (`Nsga3`, and `Tpe` and `GpEi`
//!    in their multi-objective modes, are opt-in).
//! 2. **Empty space** (nothing to sample) → [`Random`].
//! 3. **Small finite space the budget can enumerate** — a finite
//!    [`cardinality`](crate::space::SpaceSchema) `c ≤ 256` with a trial budget
//!    of at least `c` — → [`Grid`]: exhaustive
//!    enumeration is optimal when it is affordable.
//! 4. **A budget too small to fit a model** (`max_trials < 8`) →
//!    [`Qmc`]: a low-discrepancy space-filling design beats
//!    both uniform random and a starved history model on a handful of points.
//! 5. **Categorical-heavy** (at least half the parameters are categorical or
//!    boolean) → [`Tpe`]: TPE models categorical and mixed
//!    spaces natively, where a continuous GP kernel does not.
//! 6. **All-continuous with an adequate budget**, by dimension:
//!    **low-dimensional** (`dim ≤ 8`) → `GpEi` (the `gp` feature), else [`Tpe`];
//!    **medium-dimensional** (`9 ≤ dim ≤ 40`) → `Cmaes` (the `cmaes` feature) with
//!    a budget that covers it when every dimension is a non-degenerate,
//!    unstepped float with finite bounds and span, else [`Tpe`]. So a small
//!    continuous space never picks CMA-ES, whether or not `gp` is compiled in.
//! 7. **Anything else** (a mixed space that is not categorical-heavy) →
//!    [`Tpe`].
//!
//! [`Random`] is deliberately reserved for the
//! degenerate cases (rules 2); everywhere else a history-aware sampler
//! dominates uniform random as a default. `Dehb` and `Carbs` are **not**
//! auto-selected: DEHB needs a multi-fidelity objective (intermediate reports
//! against a resource budget) and CARBS needs a per-trial cost signal, neither
//! of which this static entry point can detect — selecting them blind would
//! misconfigure the study.
//!
//! # Introspection
//!
//! [`auto_sampler`] is [`auto_sampler_choice`] (the nameable
//! [`SamplerChoice`] discriminant, the pick without constructing the sampler)
//! followed by construction, so a caller can log or assert the decision without
//! building anything.
//!
//! # Cost-aware GP routing (opt-in)
//!
//! GP-EI refits its Gaussian process on every ask, and the fit factors an
//! `n × n` covariance (`O(n³)`, Rasmussen & Williams 2006, *Gaussian Processes
//! for Machine Learning*, Algorithm 2.1) — several times, for the
//! marginal-likelihood multi-start — so its per-ask cost grows cubically with
//! the completed-trial count `n`, up to the fit's `gp::MAX_TRAIN` (512)
//! sliding window.
//! [`AutoSamplerSettings::with_gp_cost_budget`] bounds that cost: when the
//! ladder picks `GpEi`, [`auto_sampler_with`] hands back a router that asks
//! GP-EI only while the **estimated per-ask cost**
//!
//! ```text
//! cost(n, d) = n³ + n²·d        n = min(completed trials, gp::MAX_TRAIN)
//! ```
//!
//! ([`gp_ask_cost`]: the Cholesky's cubic term plus the `n²·d` covariance
//! assembly, in abstract work units — the factorization's constant factor and
//! the fit's restart count are absorbed into the budget) stays within the
//! budget, and asks [`Tpe`] — the ladder's own non-GP continuous route — from
//! then on. Equivalently, GP-EI serves every ask made with at most
//! <code>[gp_cost_trial_cap](d, budget)</code> completed trials and TPE every later one.
//! The rule reads only the trial count and the dimension: **no wall clock**, so
//! the switch lands on the same trial on every machine. Completed trials stay
//! completed, so the switch happens at most once.
//!
//! [`DEFAULT_GP_COST_BUDGET`] is the stated calibration: `cost(256, 8)`, so a
//! study at the GP's largest auto-selected dimension (8) switches after its
//! 256th completed trial — half the fit window, so the budget binds before the
//! window does. The setting is **off by default** ([`AutoSamplerSettings::new`])
//! and [`auto_sampler`] never enables it, so default routing is unchanged.
//!
//! Both delegates are stateless-by-recomputation (they refit from the
//! [study view](atune_core::study::StudyView) on every ask and persist
//! nothing), so the mid-study switch is valid by construction: TPE simply
//! models the history GP-EI built. The routed study keeps single-worker
//! determinism plus replay, the promise both delegates make.

use std::sync::Arc;

#[cfg(feature = "cmaes")]
use crate::cmaes;
#[cfg(feature = "cmaes")]
use crate::cmaes::Cmaes;
#[cfg(feature = "gp")]
use crate::gp;
#[cfg(feature = "gp")]
use crate::gp::GpEi;
use atune_core::error::{Error, Result};
#[cfg(feature = "gp")]
use atune_core::sampler::SamplerState;
use atune_core::sampler::{Grid, Nsga2, Qmc, Random, Sampler, Tpe};
#[cfg(feature = "gp")]
use atune_core::space::{Assignment, Distribution, ParamValue};
use atune_core::space::{SpacePolicy, SpaceSchema, ValueKind};
#[cfg(feature = "gp")]
use atune_core::study::StudyView;
use atune_core::study::{Budget, Direction};
#[cfg(feature = "gp")]
use atune_core::trial::{FrozenTrial, TrialMeta};

/// A finite space with at most this many configurations is small enough that
/// exhaustive [`Grid`] enumeration is the right default when the budget allows.
const GRID_CARDINALITY_CAP: u64 = 256;

/// Below this many trials a study cannot usefully fit a history model, so a
/// space-filling [`Qmc`] design is preferred over a starved model or random.
/// `pub(crate)` so `diagnose`'s `BudgetStarved` reads the same floor rather
/// than mirroring it (every constant lives in one place).
pub(crate) const MIN_MODEL_TRIALS: u64 = 8;

/// The largest dimension at which a GP is the default continuous choice (its
/// Cholesky is cubic in the trial count; low-dimensional problems are where the
/// per-step cost pays off). Only referenced by the `gp` arm.
#[cfg(feature = "gp")]
const GP_MAX_DIM: usize = 8;

/// The smallest dimension at which CMA-ES is auto-selected: one above the low-
/// dimensional (`GP_MAX_DIM` = 8) range GP-EI / TPE own. Below this a continuous
/// space is "low-dimensional" and CMA-ES's covariance machinery is not worth it;
/// this floor also keeps the choice consistent whether or not the `gp` feature is
/// compiled in (a dim-3 space picks GP-EI with `gp`, TPE without — never CMA-ES).
/// Only referenced by the `cmaes` arm.
#[cfg(feature = "cmaes")]
const CMAES_MIN_DIM: usize = 9;
/// The largest dimension at which CMA-ES is auto-selected for a continuous
/// space with a large budget. Only referenced by the `cmaes` arm.
#[cfg(feature = "cmaes")]
const CMAES_MAX_DIM: usize = 40;

/// The sampler [`auto_sampler`] chose, as a nameable discriminant.
///
/// The decision without the construction, so a caller (or a test) can inspect
/// the pick. Variants for the feature-gated facade samplers exist only when
/// their feature is enabled, so a build never names a sampler it cannot
/// construct. More choices may be added; downstream matches should handle
/// choices this version does not recognize.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerChoice {
    /// Uniform [`Random`] — the degenerate-case pick.
    Random,
    /// Exhaustive [`Grid`] enumeration.
    Grid,
    /// Low-discrepancy [`Qmc`] space-filling.
    Qmc,
    /// History-aware [`Tpe`] — the general default.
    Tpe,
    /// Multi-objective [`Nsga2`].
    Nsga2,
    /// The in-house GP-EI (logEI) sampler (the `gp` feature).
    #[cfg(feature = "gp")]
    GpEi,
    /// The in-house CMA-ES sampler (the `cmaes` feature).
    #[cfg(feature = "cmaes")]
    Cmaes,
}

/// Picks a sampler for a study of this shape and budget, as a [`SamplerChoice`].
///
/// A pure function of its inputs — the same `(space, budget, directions,
/// policy)` always yields the same pick — with no RNG or ambient state. See
/// the [module docs](self) for the full rule ladder.
///
/// `policy` is the study's growth policy. With an
/// empty one the ladder is exactly what it always was. With an open
/// parameter the two bound-coupled arms are skipped — rule 3's `Grid`
/// becomes rule 4's `Qmc` (or the model rules'), rule 6's `Cmaes` arm falls
/// to its own documented `Tpe` fallback — so this function can never hand
/// back a sampler `create` would refuse.
///
/// # Errors
///
/// [`Error::Unsupported`] for a multi-objective study with an open
/// parameter: growth replay orders candidate trials by a scalar objective,
/// which is undefined for a multi-objective study. This is independent of
/// whether the sampler ranks fronts.
pub fn auto_sampler_choice(
    space: &SpaceSchema,
    budget: &Budget,
    directions: &[Direction],
    policy: &SpacePolicy,
) -> Result<SamplerChoice> {
    let open = !policy.is_empty();
    // 1. Multi-objective: choose the built-in front-ranking sampler. Growth
    //    replay itself remains single-objective because it orders candidates
    //    by one scalar objective.
    if directions.len() > 1 {
        if open {
            return Err(Error::Unsupported(
                "multi-objective growth is unsupported: growth replay orders candidate trials \
                 by a single objective, which is undefined for multi-objective studies"
                    .into(),
            ));
        }
        return Ok(SamplerChoice::Nsga2);
    }

    // 2. A degenerate space has nothing to model.
    if space.is_empty() {
        return Ok(SamplerChoice::Random);
    }

    let dim = space.len();
    let categorical = space
        .iter()
        .filter(|spec| {
            matches!(
                spec.distribution().value_kind(),
                ValueKind::Cat | ValueKind::Bool
            )
        })
        .count();

    // 3. A small, fully finite space the budget can enumerate: Grid is
    //    optimal — unless the space can grow, in which case its cardinality
    //    changes underneath the enumeration and the arm is skipped.
    if grid_fits(space, budget, open) {
        return Ok(SamplerChoice::Grid);
    }

    // 4. Too few trials to fit a history model: fill space with QMC.
    if budget.max_trials.is_some_and(|max| max < MIN_MODEL_TRIALS) {
        return Ok(SamplerChoice::Qmc);
    }

    // 5. Categorical-heavy: TPE handles categorical/mixed spaces natively.
    if categorical.saturating_mul(2) >= dim {
        return Ok(SamplerChoice::Tpe);
    }

    // 6. All-continuous with an adequate budget: a model-based continuous
    //    optimizer when one is compiled in, else TPE.
    if categorical == 0 {
        return Ok(continuous_choice(space, budget, open, dim));
    }

    // 7. A mixed space that is not categorical-heavy: TPE, the robust default.
    Ok(SamplerChoice::Tpe)
}

fn grid_fits(space: &SpaceSchema, budget: &Budget, open: bool) -> bool {
    !open
        && space.cardinality().is_some_and(|cardinality| {
            cardinality <= GRID_CARDINALITY_CAP
                && budget.max_trials.is_none_or(|max| max >= cardinality)
        })
}

fn continuous_choice(
    space: &SpaceSchema,
    budget: &Budget,
    open: bool,
    dim: usize,
) -> SamplerChoice {
    #[cfg(not(feature = "cmaes"))]
    let _ = (space, open);
    #[cfg(not(any(feature = "gp", feature = "cmaes")))]
    let _ = (budget, dim);
    #[cfg(feature = "gp")]
    if dim <= GP_MAX_DIM && budget_at_least(budget, dim.saturating_mul(4)) {
        return SamplerChoice::GpEi;
    }
    #[cfg(feature = "cmaes")]
    if cmaes_fits(space, budget, open, dim) {
        return SamplerChoice::Cmaes;
    }
    SamplerChoice::Tpe
}

#[cfg(feature = "cmaes")]
fn cmaes_fits(space: &SpaceSchema, budget: &Budget, open: bool, dim: usize) -> bool {
    // CMA-ES persists a mean and covariance in unit coordinates of a
    // fixed box, so the arm is skipped under a policy — falling to its
    // own documented `Tpe` fallback.
    // `Cmaes::new()` has no margin, so it drives only non-degenerate
    // unstepped floats with finite spans; discrete or stepped dimensions
    // would be left to its fallback, and an all-integer space has nothing
    // to adapt at all.
    !open
        && (CMAES_MIN_DIM..=CMAES_MAX_DIM).contains(&dim)
        && space
            .iter()
            .all(|spec| cmaes::is_continuous(spec.distribution()))
        && budget_at_least(budget, cmaes_min_budget(dim))
}

/// Picks a sampler for a study of this shape and budget, ready to hand to
/// [`StudyBuilder::sampler`](crate::study::StudyBuilder).
///
/// The construction counterpart of [`auto_sampler_choice`]: it makes the same
/// decision, then builds the chosen sampler with its default configuration. The
/// study loop reseeds whatever it is handed, so no seed is needed here.
///
/// ```
/// use atune::study::{Budget, Direction, Study, StudyConfig};
/// use atune::auto_sampler;
/// use atune::space::{Distribution, ParamSpec, Scale, SpacePolicy, SpaceSchema};
///
/// let space = SpaceSchema::try_new([
///     ParamSpec::try_new("x", Distribution::try_new_with_float_options(-5.0, 5.0, Scale::Linear, None)?)?,
///     ParamSpec::try_new("y", Distribution::try_new_with_float_options(-5.0, 5.0, Scale::Linear, None)?)?,
/// ])?;
/// let sampler = auto_sampler(
///     &space,
///     &Budget::new_with_trials(128),
///     &[Direction::Minimize],
///     &SpacePolicy::new(),
/// )?;
///
/// let study = Study::builder()
///     .sampler(sampler)
///     .create(StudyConfig::new("auto").with_space(space))?;
/// # let _ = study;
/// # Ok::<(), atune::Error>(())
/// ```
///
/// # Errors
///
/// As [`auto_sampler_choice`]: [`Error::Unsupported`] for a multi-objective
/// study with an open parameter.
pub fn auto_sampler(
    space: &SpaceSchema,
    budget: &Budget,
    directions: &[Direction],
    policy: &SpacePolicy,
) -> Result<Arc<dyn Sampler>> {
    auto_sampler_with(
        space,
        budget,
        directions,
        policy,
        &AutoSamplerSettings::new(),
    )
}

/// The opt-in knobs of [`auto_sampler_with`]; every one is off by default.
///
/// [`AutoSamplerSettings::new`] (also the [`Default`]) reproduces
/// [`auto_sampler`] exactly, so a caller opts into each refinement explicitly.
///
/// ```
/// use atune::auto_sampler::{AutoSamplerSettings, DEFAULT_GP_COST_BUDGET};
///
/// assert_eq!(AutoSamplerSettings::new().gp_cost_budget(), None);
/// let settings = AutoSamplerSettings::new().with_gp_cost_budget(DEFAULT_GP_COST_BUDGET);
/// assert_eq!(settings.gp_cost_budget(), Some(DEFAULT_GP_COST_BUDGET));
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AutoSamplerSettings {
    /// The per-ask GP cost budget in [`gp_ask_cost`] units, or `None` (the
    /// default) for the unrouted GP-EI pick.
    gp_cost_budget: Option<u64>,
}

impl AutoSamplerSettings {
    /// All refinements off: [`auto_sampler_with`] then behaves exactly as
    /// [`auto_sampler`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            gp_cost_budget: None,
        }
    }

    /// Enables cost-aware GP routing: when the ladder picks `GpEi`, ask GP-EI
    /// only while <code>[gp_ask_cost](n, d) <= budget</code> for the `n` completed trials
    /// (capped at the fit window) of a `d`-dimensional space, and [`Tpe`] from
    /// then on (the [module docs](self#cost-aware-gp-routing-opt-in) state the
    /// model). [`DEFAULT_GP_COST_BUDGET`] is the calibrated starting point;
    /// [`gp_cost_trial_cap`] converts any budget to its switch trial. A pick
    /// other than `GpEi` (and every build without the `gp` feature) ignores it.
    #[must_use]
    pub const fn with_gp_cost_budget(mut self, budget: u64) -> Self {
        self.gp_cost_budget = Some(budget);
        self
    }

    /// The configured per-ask GP cost budget, or `None` when routing is off.
    #[must_use]
    pub const fn gp_cost_budget(&self) -> Option<u64> {
        self.gp_cost_budget
    }
}

/// The calibrated per-ask GP cost budget: <code>[gp_ask_cost](256, 8)</code> =
/// `17_301_504`.
///
/// At the largest dimension the ladder hands to GP-EI (8), this budget keeps
/// GP-EI through the ask made with 256 completed trials — half the fit's
/// 512-trial sliding window, so the budget binds before the window caps the
/// cost — and routes every later ask to [`Tpe`]. Lower dimensions keep GP-EI a
/// little longer (`d = 2`: 257 trials), as the model's dimension term dictates.
pub const DEFAULT_GP_COST_BUDGET: u64 = gp_ask_cost(256, 8);

/// The estimated cost of one GP-EI ask that fits `n_train` completed trials in
/// a `dim`-dimensional space: `n³ + n²·d`, saturating at [`u64::MAX`].
///
/// The `n³` term is the covariance Cholesky (Rasmussen & Williams 2006,
/// Algorithm 2.1), the `n²·d` term the Matérn covariance assembly. The units
/// are abstract: the factorization's constant factor and the
/// marginal-likelihood multi-start's repeat count scale both terms alike, so
/// they fold into the budget rather than the model. Pure integer arithmetic —
/// no clock, no float — so every machine agrees on the switch trial.
///
/// ```
/// use atune::auto_sampler::gp_ask_cost;
///
/// assert_eq!(gp_ask_cost(10, 3), 1_000 + 300);
/// assert_eq!(gp_ask_cost(0, 8), 0);
/// ```
#[must_use]
pub const fn gp_ask_cost(n_train: u64, dim: u64) -> u64 {
    let square = n_train.saturating_mul(n_train);
    square
        .saturating_mul(n_train)
        .saturating_add(square.saturating_mul(dim))
}

/// The largest completed-trial count whose GP-EI ask fits `budget`: the
/// largest `n` with <code>[gp_ask_cost](n, dim) <= budget</code>.
///
/// Under [`AutoSamplerSettings::with_gp_cost_budget`] the router asks GP-EI
/// while at most this many trials have completed and [`Tpe`] once more have —
/// the exact, deterministic switch point. A cap at or above the fit window
/// (512) means the budget never binds.
///
/// ```
/// use atune::auto_sampler::{DEFAULT_GP_COST_BUDGET, gp_ask_cost, gp_cost_trial_cap};
///
/// assert_eq!(gp_cost_trial_cap(8, DEFAULT_GP_COST_BUDGET), 256);
/// assert_eq!(gp_cost_trial_cap(3, gp_ask_cost(40, 3)), 40);
/// assert_eq!(gp_cost_trial_cap(3, gp_ask_cost(40, 3) - 1), 39);
/// assert_eq!(gp_cost_trial_cap(3, u64::MAX), u64::MAX);
/// ```
#[must_use]
pub const fn gp_cost_trial_cap(dim: u64, budget: u64) -> u64 {
    // `gp_ask_cost` saturates, so every `n` fits the saturated budget.
    if budget == u64::MAX {
        return u64::MAX;
    }
    // `gp_ask_cost` is non-decreasing in `n`, and `n³ <= budget < u64::MAX`
    // bounds the answer below 2^22 (cube root of 2^64 ≈ 2^21.4), so a binary
    // search over `[0, 2^22)` is exact and short. Invariant:
    // `gp_ask_cost(low) <= budget` (true at `low = 0`) and
    // `gp_ask_cost(high) > budget` (at `high = 2^22` the cost saturates).
    let mut low = 0_u64;
    let mut high = 1_u64 << 22;
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if gp_ask_cost(mid, dim) <= budget {
            low = mid;
        } else {
            high = mid;
        }
    }
    low
}

/// [`auto_sampler`] with opt-in [`AutoSamplerSettings`].
///
/// With [`AutoSamplerSettings::new`] it is exactly [`auto_sampler`]: the same
/// decision, the same sampler, the same seeded draws. With
/// [`with_gp_cost_budget`](AutoSamplerSettings::with_gp_cost_budget) and a
/// `GpEi` pick it returns the cost-aware router described in the [module
/// docs](self#cost-aware-gp-routing-opt-in); [`auto_sampler_choice`] still
/// names `GpEi`, the sampler that opens the study.
///
/// ```
/// use atune::study::{Budget, Direction, Study, StudyConfig};
/// use atune::auto_sampler::{AutoSamplerSettings, DEFAULT_GP_COST_BUDGET, auto_sampler_with};
/// use atune::space::{Distribution, ParamSpec, Scale, SpacePolicy, SpaceSchema};
///
/// let space = SpaceSchema::try_new([
///     ParamSpec::try_new("x", Distribution::try_new_with_float_options(-5.0, 5.0, Scale::Linear, None)?)?,
///     ParamSpec::try_new("y", Distribution::try_new_with_float_options(-5.0, 5.0, Scale::Linear, None)?)?,
/// ])?;
/// let sampler = auto_sampler_with(
///     &space,
///     &Budget::new_with_trials(1000),
///     &[Direction::Minimize],
///     &SpacePolicy::new(),
///     &AutoSamplerSettings::new().with_gp_cost_budget(DEFAULT_GP_COST_BUDGET),
/// )?;
///
/// let study = Study::builder()
///     .sampler(sampler)
///     .create(StudyConfig::new("auto-cost-aware").with_space(space))?;
/// # let _ = study;
/// # Ok::<(), atune::Error>(())
/// ```
///
/// # Errors
///
/// As [`auto_sampler_choice`]: [`Error::Unsupported`] for a multi-objective
/// study with an open parameter.
pub fn auto_sampler_with(
    space: &SpaceSchema,
    budget: &Budget,
    directions: &[Direction],
    policy: &SpacePolicy,
    settings: &AutoSamplerSettings,
) -> Result<Arc<dyn Sampler>> {
    Ok(construct_sampler(
        auto_sampler_choice(space, budget, directions, policy)?,
        space,
        settings,
    ))
}

fn construct_sampler(
    choice: SamplerChoice,
    space: &SpaceSchema,
    settings: &AutoSamplerSettings,
) -> Arc<dyn Sampler> {
    // Read only by the `gp` arm; a build without it has nothing to route.
    #[cfg(not(feature = "gp"))]
    let _ = settings;
    match choice {
        SamplerChoice::Random => arc(Random::new()),
        // `Grid::try_new` can only fail on a space rule 3 already excluded (a
        // continuous parameter, or a cardinality above the grid ceiling); fall
        // back to QMC on the unreachable error rather than panic.
        SamplerChoice::Grid => Grid::try_new(space.clone()).map_or_else(|_| arc(Qmc::new()), arc),
        SamplerChoice::Qmc => arc(Qmc::new()),
        SamplerChoice::Tpe => arc(Tpe::new()),
        SamplerChoice::Nsga2 => arc(Nsga2::new()),
        #[cfg(feature = "gp")]
        SamplerChoice::GpEi => construct_gp_sampler(space, settings),
        #[cfg(feature = "cmaes")]
        SamplerChoice::Cmaes => arc(Cmaes::new()),
    }
}

#[cfg(feature = "gp")]
fn construct_gp_sampler(space: &SpaceSchema, settings: &AutoSamplerSettings) -> Arc<dyn Sampler> {
    match settings.gp_cost_budget {
        None => arc(GpEi::default()),
        Some(cost_budget) => arc(GpCostRouter::new(space.len(), cost_budget)),
    }
}

/// Erases a concrete sampler to the injected `Arc<dyn Sampler>` shape, so the
/// `match` arms above share one return type.
fn arc<S: Sampler + 'static>(sampler: S) -> Arc<dyn Sampler> {
    Arc::new(sampler)
}

/// The cost-aware GP router [`auto_sampler_with`] builds under
/// [`AutoSamplerSettings::with_gp_cost_budget`]: GP-EI while
/// <code>[gp_ask_cost](n, d)</code> fits the budget, [`Tpe`] after.
///
/// Every trait call routes on the view it is handed, by the same pure rule
/// ([`GpCostRouter::routes_to_gp`]), so one ask's `infer_relative_space` and
/// `sample_relative` agree. Both delegates are stateless-by-recomputation —
/// neither persists state — so the router persists nothing either and a
/// mid-study switch needs no hand-over.
#[cfg(feature = "gp")]
#[derive(Debug)]
struct GpCostRouter {
    /// The GP-EI delegate, with its default configuration (as the unrouted
    /// pick).
    gp: GpEi,
    /// The TPE delegate, with its default configuration (the ladder's non-GP
    /// continuous route).
    tpe: Tpe,
    /// The dimension used when the study declares no space (the space the
    /// ladder judged).
    dim: usize,
    /// The per-ask cost budget, in [`gp_ask_cost`] units.
    budget: u64,
}

#[cfg(feature = "gp")]
impl GpCostRouter {
    /// A router for a `dim`-dimensional space with per-ask cost `budget`.
    const fn new(dim: usize, budget: u64) -> Self {
        Self {
            gp: GpEi::new(),
            tpe: Tpe::new(),
            dim,
            budget,
        }
    }

    /// `true` while the next GP-EI ask on `study` fits the budget:
    /// `gp_ask_cost(min(completed, MAX_TRAIN), d) <= budget`, with `d` the
    /// declared space's dimension (the construction dimension for a
    /// define-by-run study).
    fn routes_to_gp(&self, study: &StudyView) -> bool {
        let completed = study.completed().count().min(gp::MAX_TRAIN);
        let dim = study.space().map_or(self.dim, SpaceSchema::len);
        let cost = gp_ask_cost(
            u64::try_from(completed).unwrap_or(u64::MAX),
            u64::try_from(dim).unwrap_or(u64::MAX),
        );
        cost <= self.budget
    }

    /// The delegate for this ask.
    fn route(&self, study: &StudyView) -> &dyn Sampler {
        if self.routes_to_gp(study) {
            &self.gp
        } else {
            &self.tpe
        }
    }
}

#[cfg(feature = "gp")]
impl Sampler for GpCostRouter {
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        self.route(study).infer_relative_space(study)
    }

    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        self.route(study).sample_relative(study, trial, space)
    }

    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.route(study)
            .sample_independent(study, trial, name, dist)
    }

    /// Forwarded to both delegates, so neither misses a trial whichever
    /// served it (both are no-ops today).
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        self.gp.after_trial(study, trial)?;
        self.tpe.after_trial(study, trial)
    }

    /// `None`: both delegates recompute from the view and persist nothing.
    fn state(&self) -> Result<Option<SamplerState>> {
        Ok(None)
    }

    fn snapshots_space(&self) -> bool {
        self.gp.snapshots_space() || self.tpe.snapshots_space()
    }

    fn reads_constraints(&self) -> bool {
        self.gp.reads_constraints() || self.tpe.reads_constraints()
    }

    fn reseed(&self, seed: u64) {
        self.gp.reseed(seed);
        self.tpe.reseed(seed);
    }
}

/// `true` if the trial budget allows at least `need` trials (an unbounded
/// budget always does). Only the model-based continuous arms consult it.
#[cfg(any(feature = "gp", feature = "cmaes"))]
fn budget_at_least(budget: &Budget, need: usize) -> bool {
    budget
        .max_trials
        .is_none_or(|max| u64::try_from(need).is_ok_and(|need| max >= need))
}

/// The minimum trial budget at which CMA-ES is worthwhile: it adapts a full
/// covariance and needs many evaluations, so ask for at least 50 and ~10 per
/// dimension. `pub(crate)` so `diagnose`'s `BudgetStarved` reads the same
/// floor rather than restating the formula.
#[cfg(feature = "cmaes")]
pub(crate) fn cmaes_min_budget(dim: usize) -> usize {
    dim.saturating_mul(10).max(50)
}

#[cfg(test)]
mod tests {
    use super::{AutoSamplerSettings, DEFAULT_GP_COST_BUDGET, SamplerChoice};
    #[cfg(feature = "gp")]
    use crate::gp;
    #[cfg(feature = "gp")]
    use crate::gp::GpEi;
    #[cfg(feature = "cmaes")]
    use crate::study::Study;
    #[cfg(feature = "cmaes")]
    use crate::study::StudyConfig;
    use atune_core::error;
    use atune_core::id::StudyId;
    use atune_core::sampler::Sampler;
    use atune_core::space::{Assignment, Distribution, Scale, SpacePolicy, SpaceSchema};
    use atune_core::study::{Budget, Direction, StudyView};
    use atune_core::trial::TrialState;
    use std::sync::Arc;

    fn floats(n: usize) -> SpaceSchema {
        let mut space = SpaceSchema::new();
        for i in 0..n {
            space
                .declare(
                    format!("f{i}"),
                    Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, None)
                        .unwrap(),
                )
                .unwrap();
        }
        space
    }

    fn categoricals(n: usize) -> SpaceSchema {
        let mut space = SpaceSchema::new();
        for i in 0..n {
            space
                .declare(
                    format!("c{i}"),
                    Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap(),
                )
                .unwrap();
        }
        space
    }

    const MIN: [Direction; 1] = [Direction::Minimize];

    #[test]
    fn multi_objective_picks_nsga2() {
        let choice = super::auto_sampler_choice(
            &floats(2),
            &Budget::new_with_trials(100),
            &[Direction::Minimize, Direction::Maximize],
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Nsga2);
    }

    #[test]
    fn empty_space_falls_back_to_random() {
        let choice = super::auto_sampler_choice(
            &SpaceSchema::new(),
            &Budget::new_with_trials(100),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Random);
    }

    #[test]
    fn tiny_finite_space_picks_grid() {
        // Two ternary categoricals: cardinality 9, an unbounded budget covers
        // it, so exhaustive Grid is the pick.
        let choice =
            super::auto_sampler_choice(&categoricals(2), &Budget::new(), &MIN, &SpacePolicy::new())
                .unwrap();
        assert_eq!(choice, SamplerChoice::Grid);
    }

    #[test]
    fn grid_includes_the_256_configuration_ceiling() {
        let mut space = SpaceSchema::new();
        for index in 0..8 {
            space
                .declare(format!("b{index}"), Distribution::new_with_boolean())
                .unwrap();
        }
        assert_eq!(space.cardinality(), Some(256));

        let choice = super::auto_sampler_choice(
            &space,
            &Budget::new_with_trials(256),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Grid);
    }

    #[test]
    fn grid_requires_budget_for_every_configuration() {
        let mut space = SpaceSchema::new();
        for index in 0..8 {
            space
                .declare(format!("b{index}"), Distribution::new_with_boolean())
                .unwrap();
        }
        assert_eq!(space.cardinality(), Some(256));

        let choice = super::auto_sampler_choice(
            &space,
            &Budget::new_with_trials(255),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Tpe);
    }

    #[test]
    fn grid_accepts_a_budget_equal_to_cardinality() {
        let choice = super::auto_sampler_choice(
            &categoricals(2),
            &Budget::new_with_trials(9),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Grid);
    }

    #[test]
    fn tiny_budget_picks_qmc() {
        // Three continuous params, but only three trials: too few to model, so
        // a space-filling QMC design is chosen.
        let choice = super::auto_sampler_choice(
            &floats(3),
            &Budget::new_with_trials(3),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Qmc);
    }

    #[test]
    fn categorical_heavy_picks_tpe() {
        // Three categoricals plus one float — half or more categorical, and a
        // continuous parameter makes the space non-enumerable — so TPE.
        let mut space = categoricals(3);
        space
            .declare(
                "f",
                Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, None).unwrap(),
            )
            .unwrap();
        let choice = super::auto_sampler_choice(
            &space,
            &Budget::new_with_trials(100),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Tpe);
    }

    #[test]
    fn low_dim_continuous_with_healthy_budget_picks_the_model_based_sampler() {
        let choice = super::auto_sampler_choice(
            &floats(3),
            &Budget::new_with_trials(100),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        #[cfg(feature = "gp")]
        assert_eq!(
            choice,
            SamplerChoice::GpEi,
            "with `gp`, low-dim continuous is GP-EI"
        );
        #[cfg(not(feature = "gp"))]
        assert_eq!(
            choice,
            SamplerChoice::Tpe,
            "without `gp`, it falls back to TPE"
        );
    }

    #[cfg(feature = "gp")]
    #[test]
    fn gp_ei_includes_eight_continuous_dimensions() {
        let choice = super::auto_sampler_choice(
            &floats(8),
            &Budget::new_with_trials(32),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::GpEi);
    }

    #[cfg(feature = "cmaes")]
    #[test]
    fn medium_dim_continuous_with_large_budget_picks_cmaes() {
        // Twelve continuous params (above the GP cap) with a large budget: the
        // dimension/budget regime CMA-ES is auto-selected for.
        let choice = super::auto_sampler_choice(
            &floats(12),
            &Budget::new_with_trials(1000),
            &MIN,
            &SpacePolicy::new(),
        )
        .unwrap();
        assert_eq!(choice, SamplerChoice::Cmaes);
    }

    #[cfg(feature = "cmaes")]
    #[test]
    fn medium_integer_space_uses_tpe_for_multiple_trials() {
        use atune_core::space::ParamSpec;

        let space = SpaceSchema::try_new((0..10).map(|i| {
            ParamSpec::try_new(
                format!("i{i}"),
                Distribution::try_new_with_int(0, 9).unwrap(),
            )
            .unwrap()
        }))
        .unwrap();
        let budget = Budget::new_with_trials(500);
        assert_eq!(
            super::auto_sampler_choice(&space, &budget, &MIN, &SpacePolicy::new()).unwrap(),
            SamplerChoice::Tpe
        );
        let sampler = super::auto_sampler(&space, &budget, &MIN, &SpacePolicy::new()).unwrap();
        let study = Study::builder()
            .budget(Budget::new_with_trials(4))
            .sampler(sampler)
            .create(StudyConfig::new("integer-auto").with_space(space))
            .unwrap();
        study
            .optimize(|ctx| {
                let mut score = 0.0;
                for i in 0..10 {
                    let value = ctx.suggest_int(&format!("i{i}"), 0..=9, Scale::Linear)?;
                    score += f64::from(value == 5);
                }
                Ok(score.into())
            })
            .unwrap();
        assert_eq!(study.view().unwrap().completed().count(), 4);
    }

    #[test]
    fn the_pick_is_deterministic() {
        let space = floats(3);
        let budget = Budget::new_with_trials(100);
        let a = super::auto_sampler_choice(&space, &budget, &MIN, &SpacePolicy::new()).unwrap();
        let b = super::auto_sampler_choice(&space, &budget, &MIN, &SpacePolicy::new()).unwrap();
        assert_eq!(a, b, "same inputs, same pick");
    }

    #[test]
    fn auto_sampler_constructs_a_usable_sampler() {
        // The construction counterpart returns a live sampler for a range of
        // shapes without panicking; `infer_relative_space` proves it is wired.
        use atune_core::study::StudyView;
        for space in [SpaceSchema::new(), floats(3), categoricals(2)] {
            let sampler = super::auto_sampler(
                &space,
                &Budget::new_with_trials(100),
                &MIN,
                &SpacePolicy::new(),
            )
            .unwrap();
            let view = StudyView::new(StudyId::new(0), MIN.to_vec(), Some(space));
            sampler
                .infer_relative_space(&view)
                .expect("sampler must infer a relative space");
        }
    }

    /// Runs a seeded, single-worker, wall-clock-free study of `trials` trials
    /// on `floats(dim)` with `sampler`, minimizing a shifted sphere, and returns
    /// every trial's `(number, params, state, value)`.
    fn seeded_run(
        sampler: Arc<dyn Sampler>,
        dim: usize,
        trials: u64,
    ) -> Vec<(u64, Assignment, TrialState, Option<f64>)> {
        use atune_core::clock::ManualClock;
        use atune_core::objective::{Outcome, TrialCtx};
        use atune_core::space::Scale;
        use atune_core::study::{Study, StudyConfig};

        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(trials))
            .sampler(sampler)
            .create(
                StudyConfig::new("auto-routing")
                    .with_seed(20_261_011)
                    .with_space(floats(dim)),
            )
            .unwrap();
        study
            .optimize(move |ctx: &mut TrialCtx<'_>| -> error::Result<Outcome> {
                let mut total = 0.0;
                for i in 0..dim {
                    let x = ctx.suggest_f64(&format!("f{i}"), 0.0..=1.0, Scale::Linear)?;
                    total += (x - 0.3) * (x - 0.3);
                }
                Ok(total.into())
            })
            .unwrap();
        study
            .view()
            .unwrap()
            .all()
            .map(|trial| {
                (
                    trial.number.get(),
                    trial.params.clone(),
                    trial.state,
                    trial.single_objective_value(),
                )
            })
            .collect()
    }

    #[test]
    fn settings_default_to_off() {
        assert_eq!(AutoSamplerSettings::default(), AutoSamplerSettings::new());
        assert_eq!(AutoSamplerSettings::new().gp_cost_budget(), None);
        assert_eq!(
            AutoSamplerSettings::new()
                .with_gp_cost_budget(7)
                .gp_cost_budget(),
            Some(7)
        );
    }

    /// Settings off is the default routing, draw for draw: a seeded study run
    /// through `auto_sampler_with(.., &AutoSamplerSettings::new())` samples
    /// exactly what `auto_sampler` does (GP-EI with `gp`, TPE without).
    #[test]
    fn settings_off_reproduces_auto_sampler_over_a_seeded_run() {
        let space = floats(3);
        let budget = Budget::new_with_trials(24);
        let policy = SpacePolicy::new();
        let default = super::auto_sampler(&space, &budget, &MIN, &policy).unwrap();
        let off =
            super::auto_sampler_with(&space, &budget, &MIN, &policy, &AutoSamplerSettings::new())
                .unwrap();
        let expected = seeded_run(default, 3, 24);
        assert_eq!(expected.len(), 24);
        assert_eq!(seeded_run(off, 3, 24), expected);
    }

    /// A non-GP pick ignores the cost budget: the routing setting only ever
    /// wraps a `GpEi` choice.
    #[test]
    fn the_cost_budget_leaves_non_gp_picks_alone() {
        let space = categoricals(3);
        let budget = Budget::new_with_trials(24);
        let policy = SpacePolicy::new();
        let settings = AutoSamplerSettings::new().with_gp_cost_budget(0);
        let plain = super::auto_sampler(&space, &budget, &MIN, &policy).unwrap();
        let routed = super::auto_sampler_with(&space, &budget, &MIN, &policy, &settings).unwrap();
        let view = StudyView::new(StudyId::new(0), MIN.to_vec(), Some(space));
        assert_eq!(
            plain.infer_relative_space(&view).unwrap(),
            routed.infer_relative_space(&view).unwrap()
        );
    }

    #[test]
    fn gp_ask_cost_is_the_documented_formula() {
        for n in [0_u64, 1, 2, 7, 100, 256, 512] {
            for d in [0_u64, 1, 3, 8, 40] {
                assert_eq!(
                    super::gp_ask_cost(n, d),
                    n * n * n + n * n * d,
                    "n={n}, d={d}"
                );
            }
        }
        assert_eq!(DEFAULT_GP_COST_BUDGET, 17_301_504);
        assert_eq!(
            super::gp_ask_cost(u64::MAX, 1),
            u64::MAX,
            "saturates, never wraps"
        );
    }

    /// The cap is the exact inverse of the cost: a budget of exactly
    /// `cost(n, d)` keeps `n`, one unit less keeps `n - 1`.
    #[test]
    fn the_trial_cap_inverts_the_cost_exactly() {
        for d in [0_u64, 1, 2, 3, 8, 40] {
            for n in [1_u64, 2, 7, 12, 100, 256, 257, 512, 10_000, 2_000_000] {
                let cost = super::gp_ask_cost(n, d);
                assert_eq!(super::gp_cost_trial_cap(d, cost), n, "n={n}, d={d}");
                assert_eq!(super::gp_cost_trial_cap(d, cost - 1), n - 1, "n={n}, d={d}");
            }
            assert_eq!(super::gp_cost_trial_cap(d, 0), 0);
        }
        assert_eq!(super::gp_cost_trial_cap(8, DEFAULT_GP_COST_BUDGET), 256);
        assert_eq!(super::gp_cost_trial_cap(2, DEFAULT_GP_COST_BUDGET), 257);
        assert!(
            super::gp_cost_trial_cap(8, u64::MAX) > 512,
            "a saturated budget never binds"
        );
    }

    /// Builds a minimize view over `space` with `n` completed trials (QMC
    /// params, a sphere objective), as GP-EI's own tests do.
    #[cfg(feature = "gp")]
    fn populated_view(space: &SpaceSchema, n: u64) -> StudyView {
        use atune_core::id::{StudyId, TrialId, TrialNumber};
        use atune_core::sampler::{Qmc, Sampler};
        use atune_core::space::ParamValue;
        use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};

        let study = StudyId::new(1);
        let mut view = StudyView::new(study, MIN.to_vec(), Some(space.clone()));
        for number in 0..n {
            let meta = TrialMeta::new_with_study_seed(
                TrialId::new(number + 1),
                TrialNumber::new(number),
                0,
            );
            let params = Qmc::new().sample_relative(&view, &meta, space).unwrap();
            let value: f64 = params
                .iter()
                .filter_map(|(_, v)| ParamValue::as_f64(v))
                .map(|v| v * v)
                .sum();
            let mut trial =
                FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), study, 0);
            trial.state = TrialState::Complete;
            for spec in space {
                trial
                    .distributions
                    .insert(spec.name().to_owned(), spec.distribution().clone());
            }
            trial.params = params;
            trial.values = Some(vec![value]);
            view.upsert(trial);
        }
        view
    }

    /// The router asks GP-EI while `completed <= gp_cost_trial_cap(d, budget)`
    /// and TPE from the next trial on — and each served draw is bit-identical
    /// to the delegate's own.
    #[cfg(feature = "gp")]
    #[test]
    fn the_cost_router_switches_exactly_at_the_cap() {
        use super::GpCostRouter;
        use atune_core::id::{TrialId, TrialNumber};
        use atune_core::sampler::{Sampler, Tpe};
        use atune_core::trial::TrialMeta;

        const CAP: u64 = 12;
        let space = floats(2);
        let budget = super::gp_ask_cost(CAP, 2);
        assert_eq!(super::gp_cost_trial_cap(2, budget), CAP);
        let router = GpCostRouter::new(2, budget);
        let gp = GpEi::new();
        let tpe = Tpe::new();
        for n in [0, 1, CAP - 1, CAP, CAP + 1, CAP + 2, 3 * CAP] {
            let view = populated_view(&space, n);
            let meta = TrialMeta::new_with_study_seed(TrialId::new(n + 1), TrialNumber::new(n), 9);
            let served = router.sample_relative(&view, &meta, &space).unwrap();
            assert_eq!(router.routes_to_gp(&view), n <= CAP, "n={n}");
            let expected = if n <= CAP {
                gp.sample_relative(&view, &meta, &space).unwrap()
            } else {
                tpe.sample_relative(&view, &meta, &space).unwrap()
            };
            assert_eq!(served, expected, "n={n}");
            // Deterministic: the same view routes and samples the same way.
            assert_eq!(
                router.sample_relative(&view, &meta, &space).unwrap(),
                served
            );
        }
        // One unit less budget moves the switch one trial earlier.
        let tighter = GpCostRouter::new(2, budget - 1);
        assert!(!tighter.routes_to_gp(&populated_view(&space, CAP)));
        assert!(tighter.routes_to_gp(&populated_view(&space, CAP - 1)));
        assert!(
            router.state().unwrap().is_none(),
            "the router persists nothing"
        );
    }

    /// A seeded study crosses the switch mid-run and stays valid: every trial
    /// completes with in-support values, the run replays bit for bit, the
    /// GP-served prefix matches an unrouted GP-EI run exactly, and TPE takes
    /// over after the cap.
    #[cfg(feature = "gp")]
    #[test]
    fn a_mid_study_switch_keeps_the_study_valid_and_deterministic() {
        const CAP: u64 = 10;
        const TRIALS: u64 = 24;
        let space = floats(2);
        let budget = Budget::new_with_trials(TRIALS);
        let policy = SpacePolicy::new();
        let settings = AutoSamplerSettings::new().with_gp_cost_budget(super::gp_ask_cost(CAP, 2));
        assert_eq!(
            super::auto_sampler_choice(&space, &budget, &MIN, &policy).unwrap(),
            SamplerChoice::GpEi,
            "the choice still names the opening sampler"
        );
        let routed = || {
            seeded_run(
                super::auto_sampler_with(&space, &budget, &MIN, &policy, &settings).unwrap(),
                2,
                TRIALS,
            )
        };
        let run = routed();
        assert_eq!(run.len(), 24);
        for (number, params, state, value) in &run {
            assert_eq!(*state, TrialState::Complete, "trial {number}");
            assert!(value.is_some_and(f64::is_finite), "trial {number}");
            assert_eq!(params.len(), 2, "trial {number}");
            for spec in &space {
                let v = params.get(spec.name()).unwrap();
                assert!(spec.distribution().contains(v), "trial {number}: {v:?}");
            }
        }
        assert_eq!(routed(), run, "the routed study replays bit for bit");

        // Single worker: trial `k` is asked with `k` completed trials, so trials
        // `0..=CAP` are GP-EI's and must match an unrouted GP-EI run exactly.
        let gp_only = seeded_run(
            super::auto_sampler(&space, &budget, &MIN, &policy).unwrap(),
            2,
            TRIALS,
        );
        let cap = usize::try_from(CAP).unwrap();
        assert_eq!(run[..=cap], gp_only[..=cap], "the GP prefix is unchanged");
        assert_ne!(
            run[cap + 1..],
            gp_only[cap + 1..],
            "TPE serves the trials after the cap"
        );
    }

    /// Through the public entry point, on a declared float space past Auto's
    /// GP switch, the budget alone decides the trajectory: every budget that
    /// never binds within the run (the default settings, the calibrated
    /// default, the tightest non-binding budget, a saturated one) reproduces
    /// the plain `auto_sampler` run draw for draw, while one unit tighter moves
    /// the last trial to TPE and a small budget reroutes the whole tail.
    ///
    /// The numbers: `floats(3)` with `Budget::new_with_trials(24)` is GP-EI territory
    /// (all continuous, `d = 3 <= 8`, `24 >= 4·d = 12`). Single worker, so
    /// trial `k` is asked with `k` completed trials and the run's costliest ask
    /// is trial 23's, `gp_ask_cost(23, 3) = 12_167 + 1_587 = 13_754`.
    /// - `DEFAULT_GP_COST_BUDGET` (`17_301_504`) caps `d = 3` at 257 trials and
    ///   `13_754` itself caps at 23: neither binds, so the run is unchanged.
    /// - `13_753` caps at 22: trials `0..=22` stay GP-EI's, trial 23 is TPE's
    ///   (with 23 completed, past TPE's 10-trial startup, so a modelled draw).
    /// - `gp_ask_cost(8, 3) = 512 + 192 = 704` caps at 8: GP-EI serves trials
    ///   `0..=8`, all inside its default search's ten-trial random startup,
    ///   and TPE serves every trial from 9 on. Trial 9 is still inside TPE's
    ///   own ten-trial startup, which draws the same seeded point, so the
    ///   traces part from trial 10.
    #[cfg(feature = "gp")]
    #[test]
    fn the_cost_budget_reroutes_only_once_it_binds() {
        const DIM: usize = 3;
        const TRIALS: u64 = 24;
        const SMALL_CAP: u64 = 8;
        let space = floats(DIM);
        let budget = Budget::new_with_trials(TRIALS);
        let policy = SpacePolicy::new();
        assert_eq!(
            super::auto_sampler_choice(&space, &budget, &MIN, &policy).unwrap(),
            SamplerChoice::GpEi,
            "the space is past Auto's GP switch"
        );
        let last_ask = super::gp_ask_cost(TRIALS - 1, 3);
        assert_eq!(last_ask, 13_754);
        assert_eq!(super::gp_cost_trial_cap(3, DEFAULT_GP_COST_BUDGET), 257);
        assert_eq!(super::gp_cost_trial_cap(3, last_ask), TRIALS - 1);
        assert_eq!(super::gp_cost_trial_cap(3, last_ask - 1), TRIALS - 2);
        let small = super::gp_ask_cost(SMALL_CAP, 3);
        assert_eq!(small, 704);
        assert_eq!(super::gp_cost_trial_cap(3, small), SMALL_CAP);

        let run = |settings: AutoSamplerSettings| {
            seeded_run(
                super::auto_sampler_with(&space, &budget, &MIN, &policy, &settings).unwrap(),
                DIM,
                TRIALS,
            )
        };
        let default = seeded_run(
            super::auto_sampler(&space, &budget, &MIN, &policy).unwrap(),
            DIM,
            TRIALS,
        );
        assert_eq!(default.len(), 24);

        for settings in [
            AutoSamplerSettings::new(),
            AutoSamplerSettings::new().with_gp_cost_budget(DEFAULT_GP_COST_BUDGET),
            AutoSamplerSettings::new().with_gp_cost_budget(last_ask),
            AutoSamplerSettings::new().with_gp_cost_budget(u64::MAX),
        ] {
            assert_eq!(
                run(settings),
                default,
                "a non-binding budget is the default run: {settings:?}"
            );
        }

        let last = usize::try_from(TRIALS - 1).unwrap();
        let tight = run(AutoSamplerSettings::new().with_gp_cost_budget(last_ask - 1));
        assert_eq!(tight[..last], default[..last], "GP-EI keeps trials 0..=22");
        assert_ne!(tight[last].1, default[last].1, "TPE serves trial 23");

        let cap = usize::try_from(SMALL_CAP).unwrap();
        let rerouted = run(AutoSamplerSettings::new().with_gp_cost_budget(small));
        assert_eq!(rerouted.len(), 24);
        assert_eq!(
            rerouted[..=cap],
            default[..=cap],
            "GP-EI keeps trials 0..=8"
        );
        // Below ten completed trials both GP-EI's default (Optuna) search and
        // TPE draw the same seeded random startup point, so the reroute shows
        // in the trace only from trial 10 on.
        let startup = gp::OPTUNA_STARTUP_TRIALS;
        let rerouted_trials = rerouted.iter().zip(&default).enumerate().skip(cap + 1);
        for (trial, (routed, plain)) in rerouted_trials {
            if trial < startup {
                assert_eq!(routed.1, plain.1, "shared random startup at trial {trial}");
            } else {
                assert_ne!(routed.1, plain.1, "TPE serves trial {}", routed.0);
            }
        }
    }
}
