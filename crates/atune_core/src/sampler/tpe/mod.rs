//! Tree-structured Parzen Estimator sampling — the first learning sampler.
//!
//! TPE is the workhorse of modern black-box optimization and the sampler most
//! worth getting right. Unlike [`Random`](crate::sampler::Random) and
//! [`Grid`](crate::sampler::Grid) it **learns from history**: it fits two
//! density models over the parameters seen so far — `l(x)` over the trials that
//! did well, `g(x)` over the rest — and proposes the point that most improves
//! the ratio `l(x) / g(x)`.
//!
//! The whole algorithm is **in-house**. The reference clones under
//! `references/` (Optuna, the `tpe` crate, `rust-optimizer`) informed the
//! design; none of their code is used.
//!
//! # What this implementation does, and where it matches Optuna
//!
//! Six modelling settings are on by default, promoted together after paired
//! benchmark-suite runs showed the combination losing no problem to the
//! earlier default: the multivariate kernel, discrete kernels, log scoring,
//! the linear split, Optuna bandwidths, and sharpening. Each builder taking `false` restores its earlier behavior,
//! and all six together reproduce the earlier default's seeded output bit
//! for bit:
//!
//! ```
//! use atune_core::sampler::Tpe;
//!
//! let legacy = Tpe::new()
//!     .with_multivariate(false)
//!     .with_discrete_kernels(false)
//!     .with_log_scoring(false)
//!     .with_linear_split(false)
//!     .with_optuna_bandwidth(false)
//!     .with_sharpening(false);
//! assert!(!legacy.multivariate() && !legacy.sharpening());
//! ```
//!
//! | Ingredient | Default here | With the setting off | Optuna |
//! |---|---|---|---|
//! | startup | first `n_startup_trials` (default 10) are uniform random | — | same default |
//! | split quantile | [`with_linear_split`](Tpe::with_linear_split): `min(ceil(0.1·n), 25)` | `n_good = ceil(gamma·√n)`, `gamma = 0.25` | `TPESampler`'s default is the linear one; `hyperopt_default_gamma` is the sub-linear one |
//! | numeric density | adaptive truncated-Gaussian mixture + broad prior at 0.5 | — | same (adaptive Parzen) |
//! | numeric bandwidth | [`with_optuna_bandwidth`](Tpe::with_optuna_bandwidth): gaps among each estimator's observations, floor `width / min(100, n + 2)` per estimator | larger neighbour gap (prior mean included), floor `1/n` shared by `l` and `g` | Optuna's magic clip without endpoints |
//! | categorical density | weighted counts + uniform prior mass | — | same |
//! | recency weighting | old trials ramped from `1/n` to `1`, newest 25 flat | — | Optuna `default_weights` |
//! | candidates | `n_ei_candidates` (default 24) drawn from `l`, argmax of `log l − log g` | — | same default |
//! | multivariate | [`with_multivariate`](Tpe::with_multivariate): one mixture of product kernels per group | joint split, product of per-parameter marginals, joint candidate score | Optuna `multivariate=True` |
//! | sharpening | [`with_sharpening`](Tpe::with_sharpening), with the multivariate kernel: twice the candidates, half from a sharpened `l′`, scored by `log l′ − log g′` after 30 observations | none | none (atune's own) |
//! | integer, stepped and categorical kernels | [`with_discrete_kernels`](Tpe::with_discrete_kernels): grid-cell masses and Aitchison–Aitken kernels | snapped continuous kernel, weighted counts | Optuna's discrete truncated normal and categorical kernel |
//! | scoring arithmetic | [`with_log_scoring`](Tpe::with_log_scoring): `logsumexp`, no floor | linear mixture sum, floored before the logarithm | Optuna scores in log space |
//! | group decomposition | parameters partitioned by which trials recorded them | — | Optuna `group=True` |
//! | pending awareness | **constant liar**: running trials imputed with the worst objective | ignored | Optuna `constant_liar=True` |
//! | constraints | off; opt-in [`with_constraints`](Tpe::with_constraints): feasible trials first by objective, infeasible ones after by total violation | — | Optuna `constraints_func` |
//! | MOTPE split | off (multi-objective studies sample uniformly); opt-in [`with_hssp`](Tpe::with_hssp): nondomination rank fronts, HSSP at the partial front, uniform good-set component weights | — | Optuna 5 multi-objective TPE |
//!
//! ## The two splits
//!
//! The default linear-capped split, `min(ceil(0.1·n), 25)`, is
//! `TPESampler`'s own default. [`with_linear_split(false)`](Tpe::with_linear_split)
//! selects the sub-linear `ceil(gamma·√n)` (Optuna's
//! `hyperopt_default_gamma`), which keeps the "good" set small and sharply
//! focused as the study grows, so `l(x)` tracks the current best region
//! rather than diluting across a linearly-growing quantile; it was atune's
//! earlier default, and [`with_gamma`](Tpe::with_gamma) sets its factor.
//!
//! ## Group decomposition, precisely
//!
//! Two parameters are placed in the **same group** exactly when the set of
//! visible (`Complete`/`Pruned`) trials that recorded one is identical to the
//! set that recorded the other. Each group is modelled jointly (a shared
//! good/bad split over the trials that carry the whole group, then one
//! mixture of product kernels, or with the multivariate kernel off a Parzen
//! estimator per parameter); different groups are independent. A parameter
//! that no visible trial has recorded, or whose group has fewer than
//! `n_startup_trials` completed observations, falls back to a **uniform draw**,
//! bit-for-bit the one [`Random`](crate::sampler::Random) would make. For a
//! study with a declared [`SpaceSchema`](crate::space::SpaceSchema) — where
//! every trial records every parameter — this is a single group, i.e. ordinary
//! multivariate TPE.
//!
//! # Optuna kernels
//!
//! Three of the default settings bring the estimators close to Optuna's
//! (`optuna/samplers/_tpe/parzen_estimator.py`,
//! `probability_distributions.py`). Turning one off changes seeded output to
//! the earlier default behavior of that ingredient.
//!
//! - [`with_multivariate`](Tpe::with_multivariate) models each group with
//!   **one** mixture whose components are products of per-dimension kernels
//!   (Falkner et al., 2018, *BOHB*; Optuna `multivariate=True`), instead of a
//!   product of per-parameter mixtures. A candidate then scores well only
//!   where a single good trial sits close in every coordinate, so the search
//!   follows correlated valleys.
//! - [`with_discrete_kernels`](Tpe::with_discrete_kernels) models an integer
//!   or stepped parameter by the Gaussian's mass on each grid cell (Optuna's
//!   discrete truncated normal) instead of a continuous density snapped
//!   afterwards, and a categorical one by Aitchison–Aitken kernels
//!   (Aitchison and Aitken, 1976) with Optuna's smoothing
//!   `prior_weight / n_kernels` instead of plain weighted counts.
//! - [`with_log_scoring`](Tpe::with_log_scoring) evaluates every mixture as a
//!   `logsumexp` with no floor, so `log l(x) − log g(x)` stays finite and
//!   ordered where the linear sum underflows to the density floor.
//!
//! They compose, and they keep the per-trial seeding and the constant liar:
//! the candidate RNG and the gathered observations are the same in every
//! combination.
//!
//! # Pending awareness (the constant liar), wired through the loop
//!
//! [`StudyView::running`](crate::study::StudyView::running) exposes the trials
//! other workers have in flight. TPE imputes each of them with the **worst
//! objective observed so far** and folds them into the split as if they were
//! completed. Because the worst value lands them in the "bad" set `g(x)`, the
//! acquisition is *repelled* from regions already being explored, so N parallel
//! workers spread out instead of piling onto the same optimum. This is the
//! specific machinery the `rust-optimizer` crate built and never plumbed into
//! its loop; here it runs on every relative and independent decision, and a
//! test with real running trials in the view proves it moves the sample.
//!
//! The worst-value liar (rather than the running mean) is deliberate: it is the
//! conservative choice — it never makes an in-flight region look *attractive*,
//! only unattractive — which is exactly the repulsion a parallel sweep wants.
//!
//! # Constraints, when asked to read them
//!
//! By default TPE models the objective alone, so a region that scores well
//! but violates its constraints attracts the search as strongly as any other.
//! [`with_constraints(true)`](Tpe::with_constraints) makes the split
//! feasibility-first: trials whose recorded constraints
//! ([`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints),
//! **`≤ 0` satisfied**) all hold are ordered by objective ahead of every
//! violating trial, and violating trials are ordered by
//! [`total_violation`](crate::pareto::total_violation). The good set `l(x)` is
//! therefore drawn from feasible trials while any exist, and from the least
//! violating ones otherwise. A trial that recorded no constraints counts as
//! feasible, so a study that records none samples exactly as before. Pending
//! trials take the worst observed violation along with the worst objective.
//! The setting opts the sampler into
//! [`reads_constraints`](crate::sampler::Sampler::reads_constraints), which is what makes the
//! study attach constraint values to its ask-time view.
//!
//! # State is data, not object innards
//!
//! TPE keeps **no hidden mutable state**. Every decision is recomputed from the
//! [`StudyView`](crate::study::StudyView) it is handed, which is itself a fold
//! of storage. [`state`](Sampler::state) therefore returns `None`, and
//! [`reseed`](Sampler::reseed) is a no-op: the candidate RNG is keyed on
//! [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed), exactly
//! as the stateless samplers are. The consequence is the property that
//! matters: a study torn down and reopened (through
//! [`JournalStorage`](crate::storage::JournalStorage), say) **continues
//! identically**, because the reopened study replays the same history into the
//! same view and TPE draws the same conclusion. Nothing to persist means
//! nothing to desynchronize across processes.
//!
//! # Determinism
//!
//! TPE is **history-dependent**, so it does *not* get trial-number determinism
//! under parallelism: which trials
//! have completed — and therefore what `l` and `g` look like — depends on
//! completion order, which is thread scheduling. What it does promise:
//!
//! - **single-worker determinism** — one worker, a fixed seed, an empty
//!   template queue: the whole trace is reproducible, because each trial's
//!   candidates are seeded from its number and the history it sees is fixed;
//! - **replayability** — a parallel run's journal replays to exactly the study
//!   that ran, and parallelism cannot corrupt TPE's "state" because it has
//!   none.
//!
//! Both are asserted by this module's tests.
// Design provenance:
// the determinism contract — `docs/concepts/determinism.md`.

mod joint;
mod math;
mod parzen;

use crate::error::{Error, Result};
use crate::pareto::total_violation;
use crate::pareto::{Point, hssp, non_domination_ranks};
use crate::sampler::Random;
use crate::seed::{rng_from_seed, seed_for_name};
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialMeta};
use joint::{DimSpec, JointParzen};
use parzen::{Bandwidth, CategoricalParzen, NumericParzen};
use rand_chacha::ChaCha8Rng;
use std::borrow::Borrow;
use std::collections::BTreeMap;

/// Default number of initial uniform-random trials before TPE engages.
const DEFAULT_STARTUP_TRIALS: usize = 10;

/// Default number of candidate points scored per decision.
const DEFAULT_EI_CANDIDATES: usize = 24;

/// Default split quantile: `n_good = ceil(gamma·√n)`.
const DEFAULT_GAMMA: f64 = 0.25;

/// The good-set cap of the linear split, `min(ceil(0.1·n), 25)`.
const LINEAR_SPLIT_CAP: usize = 25;

/// Default weight of the prior in every Parzen estimator.
const DEFAULT_PRIOR_WEIGHT: f64 = 1.0;

/// The observations a group needs before [`Tpe::with_sharpening`] sharpens
/// its kernels: three default startup phases, so the first model-guided
/// trials still explore under the configured bandwidth.
const SHARPEN_AFTER: usize = 30;

/// A Tree-structured Parzen Estimator sampler.
///
/// Construct one with [`Tpe::new`] (the defaults it documents) and hand it to a
/// study through [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler).
/// The knobs below are the only configuration; everything else is derived from
/// the study's history on each decision. See the module-level documentation
/// for the algorithm.
///
/// ```
/// use atune_core::sampler::Tpe;
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
/// use atune_core::study::{Budget, Study, StudyConfig};
/// use std::sync::Arc;
///
/// let space = SpaceSchema::new([
///     ParamSpec::new("x", Distribution::float(-5.0, 5.0).unwrap()).unwrap(),
///     ParamSpec::new("y", Distribution::float(-5.0, 5.0).unwrap()).unwrap(),
/// ])
/// .unwrap();
///
/// let study = Study::builder()
///     .sampler(Arc::new(Tpe::new()))
///     .budget(Budget::trials(60))
///     .create(StudyConfig::new("sphere").with_seed(0).with_space(space))
///     .unwrap();
///
/// study
///     .optimize(|ctx| {
///         let x = ctx.suggest_f64("x", -5.0..=5.0, atune_core::space::Scale::Linear)?;
///         let y = ctx.suggest_f64("y", -5.0..=5.0, atune_core::space::Scale::Linear)?;
///         Ok((x * x + y * y).into())
///     })
///     .unwrap();
///
/// // TPE concentrates near the origin, so the best is well below a random draw.
/// let best = study.best_trial().unwrap().unwrap();
/// assert!(best.single_objective_value().unwrap() < 1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool is an independent switch of a published builder, not a state machine"
)]
pub struct Tpe {
    /// Trials sampled uniformly at random before TPE engages.
    startup_trials: usize,
    /// Candidate points drawn from `l` and scored per decision.
    ei_candidates: usize,
    /// The split quantile factor in `n_good = ceil(gamma·√n)`.
    gamma: f64,
    /// The prior's weight in every Parzen estimator.
    prior_weight: f64,
    /// Whether running trials are imputed with the worst objective (the liar).
    constant_liar: bool,
    /// Whether the split is feasibility-first over recorded constraints.
    constraints: bool,
    /// Whether each group is one mixture of product kernels.
    multivariate: bool,
    /// Whether discrete and categorical parameters use their own kernels.
    discrete_kernels: bool,
    /// Whether mixtures are scored in log space.
    log_scoring: bool,
    /// Whether multi-objective studies use nondomination ranks and HSSP.
    hssp: bool,
    /// Whether the split is `min(ceil(0.1·n), 25)` instead of `ceil(gamma·√n)`.
    linear_split: bool,
    /// Whether numeric bandwidths follow Optuna's per-estimator rule.
    optuna_bandwidth: bool,
    /// Whether the multivariate kernel adds sharpened candidates and scoring.
    sharpening: bool,
}

impl Default for Tpe {
    fn default() -> Self {
        Self::new()
    }
}

impl Tpe {
    /// A TPE sampler with the default settings.
    ///
    /// `n_startup_trials = 10`, `n_ei_candidates = 24`, `gamma = 0.25` (read
    /// only by the sub-linear split), `prior_weight = 1.0`, constant liar
    /// **on**, the multivariate kernel, discrete kernels, log scoring, the
    /// linear split, Optuna bandwidths and sharpening **on**, and constraints
    /// and MOTPE/HSSP **off**.
    ///
    /// The six modelling settings became defaults together; before that each
    /// was off. Pass `false` to their builders
    /// ([`with_multivariate`](Tpe::with_multivariate),
    /// [`with_discrete_kernels`](Tpe::with_discrete_kernels),
    /// [`with_log_scoring`](Tpe::with_log_scoring),
    /// [`with_linear_split`](Tpe::with_linear_split),
    /// [`with_optuna_bandwidth`](Tpe::with_optuna_bandwidth),
    /// [`with_sharpening`](Tpe::with_sharpening)) to reproduce the earlier
    /// default's seeded output bit for bit.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            startup_trials: DEFAULT_STARTUP_TRIALS,
            ei_candidates: DEFAULT_EI_CANDIDATES,
            gamma: DEFAULT_GAMMA,
            prior_weight: DEFAULT_PRIOR_WEIGHT,
            constant_liar: true,
            constraints: false,
            multivariate: true,
            discrete_kernels: true,
            log_scoring: true,
            hssp: false,
            linear_split: true,
            optuna_bandwidth: true,
            sharpening: true,
        }
    }

    /// Sets how many initial trials are sampled uniformly before TPE engages.
    ///
    /// Too few and the first density models are fit on noise; the default of 10
    /// matches Optuna.
    #[must_use]
    pub const fn with_startup_trials(mut self, n: usize) -> Self {
        self.startup_trials = n;
        self
    }

    /// Sets how many candidate points are scored per decision.
    ///
    /// More candidates sharpen the argmax at linear cost; the default is 24.
    #[must_use]
    pub const fn with_ei_candidates(mut self, n: usize) -> Self {
        self.ei_candidates = if n == 0 { 1 } else { n };
        self
    }

    /// Sets the split quantile factor `gamma` in `n_good = ceil(gamma·√n)`.
    ///
    /// Larger `gamma` widens the "good" set. The raw value is retained by this
    /// infallible builder; it must be finite and in `(0, 1]` when sampling.
    /// Read only with [`with_linear_split(false)`](Self::with_linear_split):
    /// the default linear split ignores it.
    #[must_use]
    pub const fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Sets the prior weight used in every Parzen estimator.
    #[must_use]
    pub const fn with_prior_weight(mut self, weight: f64) -> Self {
        self.prior_weight = weight;
        self
    }

    /// Turns the pending-aware constant liar on or off.
    ///
    /// On by default. With it off, running trials are ignored and parallel
    /// workers no longer repel from one another — useful only for isolating the
    /// effect in a test.
    #[must_use]
    pub const fn with_constant_liar(mut self, on: bool) -> Self {
        self.constant_liar = on;
        self
    }

    /// Turns the feasibility-first split over recorded constraints on or off.
    ///
    /// Off by default, which keeps the objective-only split and a raw ask-time
    /// view. On, trials whose recorded constraints all hold (**`≤ 0`
    /// satisfied**) are ordered by objective ahead of every violating trial,
    /// and violating trials are ordered by
    /// [`total_violation`](crate::pareto::total_violation), so the good set
    /// `l(x)` comes from feasible trials while any exist. A trial that recorded
    /// no constraints counts as feasible. The study then attaches constraint
    /// values to the ask-time view
    /// ([`reads_constraints`](crate::sampler::Sampler::reads_constraints)), at
    /// the cost of one state read per newly synced finished trial.
    #[must_use]
    pub const fn with_constraints(mut self, on: bool) -> Self {
        self.constraints = on;
        self
    }

    /// Whether the split is feasibility-first over recorded constraints.
    #[must_use]
    pub const fn constraints(&self) -> bool {
        self.constraints
    }

    /// Turns multivariate TPE — one mixture of product kernels per group —
    /// on or off.
    ///
    /// On by default. Off keeps the joint split with a product of
    /// per-parameter estimators, `l(x) = Πᵈ lᵈ(xᵈ)`, the earlier default.
    /// On, each co-occurrence
    /// group is modelled by one mixture with a component per weighted trial
    /// (plus the prior), each component a product of per-parameter kernels:
    /// `l(x) = Σₖ wₖ Πᵈ Kₖ,ᵈ(xᵈ)`, and candidates are drawn jointly from it.
    /// This is Optuna's `multivariate=True` (`_MixtureOfProductDistribution`
    /// in `optuna/samplers/_tpe/probability_distributions.py`; Falkner et al.,
    /// 2018). It captures correlation between parameters, at a cost linear in
    /// trials times parameters per candidate. Categorical parameters join the
    /// mixture with indicator kernels, or with Aitchison–Aitken kernels under
    /// [`with_discrete_kernels`](Tpe::with_discrete_kernels).
    ///
    /// ```
    /// use atune_core::sampler::Tpe;
    ///
    /// assert!(Tpe::new().multivariate());
    /// assert!(!Tpe::new().with_multivariate(false).multivariate());
    /// ```
    #[must_use]
    pub const fn with_multivariate(mut self, on: bool) -> Self {
        self.multivariate = on;
        self
    }

    /// Whether each group is one mixture of product kernels.
    #[must_use]
    pub const fn multivariate(&self) -> bool {
        self.multivariate
    }

    /// Turns Optuna's discrete and categorical kernels on or off.
    ///
    /// On by default. Off (the earlier default), an integer or stepped
    /// parameter is modelled by the continuous unit-interval density and
    /// snapped to its grid afterwards, and a categorical one by
    /// recency-weighted counts plus uniform prior mass. On:
    ///
    /// - an **integer or stepped** parameter's kernel is the Gaussian's mass
    ///   on each grid point's cell, `[v − step/2, v + step/2]` (for a log
    ///   integer `[ln(v − ½), ln(v + ½)]`), truncated to the union of the cells
    ///   — Optuna's `_BatchedDiscreteTruncNormDistributions` and its log
    ///   variant. Probability lives on the grid, so a candidate is scored by
    ///   the mass of the value it will become;
    /// - a **categorical or boolean** parameter's kernel is Aitchison–Aitken,
    ///   `(ε + [c = cᵢ]) / (1 + kε)` with `ε = prior_weight / n_kernels`,
    ///   Optuna's categorical kernel (Aitchison and Aitken, 1976), which
    ///   spreads every observation's mass a little over all choices.
    ///
    /// ```
    /// use atune_core::sampler::Tpe;
    ///
    /// assert!(Tpe::new().discrete_kernels());
    /// assert!(!Tpe::new().with_discrete_kernels(false).discrete_kernels());
    /// ```
    #[must_use]
    pub const fn with_discrete_kernels(mut self, on: bool) -> Self {
        self.discrete_kernels = on;
        self
    }

    /// Whether discrete and categorical parameters use their own kernels.
    #[must_use]
    pub const fn discrete_kernels(&self) -> bool {
        self.discrete_kernels
    }

    /// Turns log-space scoring on or off.
    ///
    /// On by default. Off (the earlier default), a mixture's density is the
    /// linear sum of its components, floored at `1e-12` before the
    /// logarithm. On, it is
    /// `logsumexp` over the components' log terms with no floor, as Optuna
    /// computes it, so `log l(x) − log g(x)` stays finite and keeps its order
    /// where every component underflows — far from all observations, or over
    /// many dimensions of a multivariate mixture — instead of collapsing to
    /// a tie at the floor. Where nothing underflows the two agree to
    /// rounding.
    ///
    /// ```
    /// use atune_core::sampler::Tpe;
    ///
    /// assert!(Tpe::new().log_scoring());
    /// assert!(!Tpe::new().with_log_scoring(false).log_scoring());
    /// ```
    #[must_use]
    pub const fn with_log_scoring(mut self, on: bool) -> Self {
        self.log_scoring = on;
        self
    }

    /// Whether mixtures are scored in log space.
    #[must_use]
    pub const fn log_scoring(&self) -> bool {
        self.log_scoring
    }

    /// Turns Optuna 5-style multi-objective TPE splitting on or off.
    ///
    /// Off by default: a multi-objective study uses uniform random sampling,
    /// preserving the legacy behavior. On, complete and pruned observations
    /// are ranked by nondomination fronts; HSSP chooses the required subset of
    /// the last partial front. The good-set Parzen components receive uniform
    /// weights, as in Optuna 5.0.0, while the bad set keeps the usual recency
    /// weights. The split and all weights are deterministic. Single-objective
    /// studies keep their existing split and seeded output.
    ///
    /// Exact hypervolume calculations within HSSP use the existing WFG path
    /// for objective counts above three.
    ///
    /// ```
    /// use atune_core::sampler::Tpe;
    ///
    /// assert!(Tpe::new().with_hssp(true).hssp());
    /// assert!(!Tpe::new().hssp());
    /// ```
    #[must_use]
    pub const fn with_hssp(mut self, on: bool) -> Self {
        self.hssp = on;
        self
    }

    /// Whether multi-objective studies use nondomination ranks and HSSP.
    #[must_use]
    pub const fn hssp(&self) -> bool {
        self.hssp
    }

    /// Turns Optuna's linear-capped split on or off.
    ///
    /// On by default: the good set holds `min(ceil(0.1·n), 25)` of the `n`
    /// ranked observations, the `default_gamma` that Optuna's `TPESampler`
    /// uses unless told otherwise, and [`with_gamma`](Tpe::with_gamma) is not
    /// read (it is still validated). Off (the earlier default), it holds
    /// `ceil(gamma·√n)` (Optuna's `hyperopt_default_gamma`). Either rule is clamped so both sets stay
    /// non-empty, and the multi-objective HSSP split takes its size from the
    /// same rule.
    ///
    /// ```
    /// use atune_core::sampler::Tpe;
    ///
    /// assert!(Tpe::new().linear_split());
    /// assert!(!Tpe::new().with_linear_split(false).linear_split());
    /// ```
    #[must_use]
    pub const fn with_linear_split(mut self, on: bool) -> Self {
        self.linear_split = on;
        self
    }

    /// Whether the split is `min(ceil(0.1·n), 25)` instead of `ceil(gamma·√n)`.
    #[must_use]
    pub const fn linear_split(&self) -> bool {
        self.linear_split
    }

    /// Turns Optuna's numeric bandwidth rule on or off.
    ///
    /// On by default. Off (the earlier default), every numeric kernel's sigma
    /// is the larger gap to its neighbours, the prior's mean among them,
    /// clamped below by one floor, `1/n` of the unit width for `n` split
    /// observations (within `[0.005, 1]`), shared by `l` and `g`. On, each
    /// estimator follows
    /// Optuna's `_ParzenEstimator` with its default `consider_endpoints=False`
    /// and `consider_magic_clip=True`: gaps among its own observations only,
    /// the outermost taking their inner gap, clamped below by
    /// `width / min(100, n + 2)` for its own `n` observations, where an integer
    /// or stepped axis under the discrete kernels has its cells' extended
    /// width.
    ///
    /// ```
    /// use atune_core::sampler::Tpe;
    ///
    /// assert!(Tpe::new().optuna_bandwidth());
    /// assert!(!Tpe::new().with_optuna_bandwidth(false).optuna_bandwidth());
    /// ```
    #[must_use]
    pub const fn with_optuna_bandwidth(mut self, on: bool) -> Self {
        self.optuna_bandwidth = on;
        self
    }

    /// Whether numeric bandwidths follow Optuna's per-estimator rule.
    #[must_use]
    pub const fn optuna_bandwidth(&self) -> bool {
        self.optuna_bandwidth
    }

    /// Turns sharpening of the multivariate kernel on or off.
    ///
    /// On by default (atune's own; off is the earlier default). On, and with
    /// [`with_multivariate`](Tpe::with_multivariate), each decision scores
    /// twice [`n_ei_candidates`](Tpe::with_ei_candidates), drawn alternately
    /// from `l` and from a sharpened `l′`, and keeps the argmax of
    /// `log l′ − log g′`. Once a group has 30 observations (three default
    /// startup phases), `l′` and `g′` are its mixtures rebuilt with Optuna's
    /// neighbour gaps and a lower floor, the smaller of Optuna's magic clip
    /// and `0.08 · width · (n + 2)^(−1/d)` for `n` observations over `d`
    /// parameters; before that they are `l` and `g`. The floor scales as the
    /// observations' nearest-neighbour spacing, so the kernels sharpen most
    /// in few dimensions, and the unsharpened proposals keep exploring.
    /// Without the multivariate kernel the setting has no effect, and it
    /// stands aside for a group once any observation drew a parameter from a
    /// different distribution than the one modelled — an open range that
    /// grew, whose optimum lies outside the region sharpening would refine.
    ///
    /// ```
    /// use atune_core::sampler::Tpe;
    ///
    /// assert!(Tpe::new().sharpening());
    /// assert!(!Tpe::new().with_sharpening(false).sharpening());
    /// ```
    #[must_use]
    pub const fn with_sharpening(mut self, on: bool) -> Self {
        self.sharpening = on;
        self
    }

    /// Whether the multivariate kernel adds sharpened candidates and scoring.
    #[must_use]
    pub const fn sharpening(&self) -> bool {
        self.sharpening
    }

    /// Checks the configuration at the fallible sampler boundary.
    ///
    /// The public builders remain infallible for compatibility, so malformed
    /// floating-point knobs are rejected when a decision would use them. The
    /// candidate count has no arbitrary upper bound: a caller may deliberately
    /// select a large search budget, and TPE does not allocate a candidate
    /// vector proportional to that count.
    fn validate(&self) -> Result<()> {
        if self.ei_candidates == 0 {
            return Err(Error::InvalidSpace(
                "TPE EI candidate count must be at least 1".into(),
            ));
        }
        if !(self.gamma.is_finite() && self.gamma > 0.0 && self.gamma <= 1.0) {
            return Err(Error::InvalidSpace(format!(
                "TPE gamma must be finite and in (0, 1], got {}",
                self.gamma
            )));
        }
        if !self.prior_weight.is_finite() || self.prior_weight <= 0.0 {
            return Err(Error::InvalidSpace(format!(
                "TPE prior weight must be finite and positive, got {}",
                self.prior_weight
            )));
        }
        Ok(())
    }

    /// The single objective direction, or `None` if the study is not
    /// single-objective (TPE here models one objective; MOTPE is future work).
    fn single_direction(study: &StudyView) -> Option<Direction> {
        match study.directions() {
            [direction] => Some(*direction),
            _ => None,
        }
    }

    /// Gathers modelling observations for `params` from the view.
    ///
    /// Completed and pruned trials contribute their objective; running and
    /// paused trials contribute the **worst observed objective** (the constant
    /// liar) when it is enabled. A trial that recorded none of `params`, or
    /// whose objective is not finite, is skipped. With constraints on, each
    /// observation carries its total violation and pending ones the worst
    /// observed; otherwise every violation is zero.
    fn gather(&self, study: &StudyView, direction: Direction, params: &[Param<'_>]) -> Vec<Obs> {
        let mut observations = Vec::with_capacity(study.len());
        let mut worst_loss = f64::NEG_INFINITY;
        let mut worst_violation = 0.0_f64;

        for trial in study.visible() {
            let Some(value) = trial.single_objective_value() else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            let loss = normalize_loss(value, direction);
            worst_loss = worst_loss.max(loss);
            let violation = if self.constraints {
                total_violation(&trial.constraints)
            } else {
                0.0
            };
            worst_violation = worst_violation.max(violation);
            observations.push(Obs {
                number: trial.number.get(),
                loss,
                // The scalar loss is sufficient for a single-objective view.
                losses: Vec::new(),
                violation,
                coords: coords_of(trial, params),
                pending: false,
                moved: moved(trial, params),
            });
        }

        if self.constant_liar && worst_loss.is_finite() {
            for trial in study.running() {
                observations.push(Obs {
                    number: trial.number.get(),
                    loss: worst_loss,
                    losses: Vec::new(),
                    violation: worst_violation,
                    coords: coords_of(trial, params),
                    pending: true,
                    moved: moved(trial, params),
                });
            }
        }

        observations
    }

    /// Gathers full objective vectors for opt-in MOTPE. Directions are
    /// normalized here so Pareto ranking can use an all-minimize relation.
    fn gather_multi(&self, study: &StudyView, params: &[Param<'_>]) -> Vec<Obs> {
        let directions = study.directions();
        let mut observations = Vec::new();
        let mut worst_losses = vec![f64::NEG_INFINITY; directions.len()];
        let mut worst_violation = 0.0_f64;

        for trial in study.visible() {
            let Some(values) = trial.values.as_deref() else {
                continue;
            };
            if values.len() != directions.len() || values.iter().any(|value| !value.is_finite()) {
                continue;
            }
            let losses: Vec<f64> = values
                .iter()
                .zip(directions)
                .map(|(&value, &direction)| normalize_loss(value, direction))
                .collect();
            for (worst, &loss) in worst_losses.iter_mut().zip(&losses) {
                *worst = worst.max(loss);
            }
            let violation = if self.constraints {
                total_violation(&trial.constraints)
            } else {
                0.0
            };
            worst_violation = worst_violation.max(violation);
            observations.push(Obs {
                number: trial.number.get(),
                loss: losses.first().copied().unwrap_or(0.0),
                losses,
                violation,
                coords: coords_of(trial, params),
                pending: false,
                moved: moved(trial, params),
            });
        }

        if self.constant_liar && worst_losses.iter().all(|loss| loss.is_finite()) {
            for trial in study.running() {
                observations.push(Obs {
                    number: trial.number.get(),
                    loss: worst_losses.first().copied().unwrap_or(0.0),
                    losses: worst_losses.clone(),
                    violation: worst_violation,
                    coords: coords_of(trial, params),
                    pending: true,
                    moved: moved(trial, params),
                });
            }
        }
        observations
    }

    /// Collects the same scalar observations and liar maxima as gather.
    fn gather_single(
        &self,
        study: &StudyView,
        direction: Direction,
        name: &str,
        dist: &Distribution,
    ) -> (Vec<ScalarObs>, usize) {
        let mut observations = Vec::with_capacity(study.len());
        let mut worst_loss = f64::NEG_INFINITY;
        let mut worst_violation = 0.0_f64;
        if matches!(dist, Distribution::Float { .. }) {
            for (number, state, value, recorded_violation, x) in study.scalar_float_history(name) {
                if !matches!(
                    state,
                    crate::trial::TrialState::Complete | crate::trial::TrialState::Pruned
                ) {
                    continue;
                }
                let Some(value) = value.filter(|v| v.is_finite()) else {
                    continue;
                };
                let loss = normalize_loss(value, direction);
                let violation = if self.constraints {
                    recorded_violation
                } else {
                    0.0
                };
                worst_loss = worst_loss.max(loss);
                worst_violation = worst_violation.max(violation);
                if let Some(draw) = x.and_then(|x| value_to_draw(dist, &ParamValue::F64(x))) {
                    observations.push((number, violation, loss, draw));
                }
            }
        } else {
            for trial in study.visible() {
                let Some(value) = trial.single_objective_value().filter(|v| v.is_finite()) else {
                    continue;
                };
                let loss = normalize_loss(value, direction);
                let violation = if self.constraints {
                    total_violation(&trial.constraints)
                } else {
                    0.0
                };
                // Include trials missing this parameter in the liar's maxima,
                // exactly as gather does before group membership is filtered.
                worst_loss = worst_loss.max(loss);
                worst_violation = worst_violation.max(violation);
                if let Some(draw) = trial.params.get(name).and_then(|v| value_to_draw(dist, v)) {
                    observations.push((trial.number.get(), violation, loss, draw));
                }
            }
        }
        let completed = observations.len();
        if self.constant_liar && worst_loss.is_finite() {
            for trial in study.running() {
                if let Some(draw) = trial.params.get(name).and_then(|v| value_to_draw(dist, v)) {
                    observations.push((trial.number.get(), worst_violation, worst_loss, draw));
                }
            }
        }
        (observations, completed)
    }

    /// Single-parameter marginal path, with coordinates stored inline instead
    /// of allocating a name map and objective vector for every observation.
    fn sample_single(
        &self,
        study: &StudyView,
        direction: Direction,
        meta: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        let (observations, completed) = self.gather_single(study, direction, name, dist);
        if completed < self.startup_trials {
            return Self::uniform(meta, name, dist);
        }

        let n = observations.len();
        let n_good = if self.linear_split {
            linear_split_point(n)
        } else {
            split_point(n, self.gamma)
        };
        let (good, bad) = scalar_draws(observations, n_good);
        let bandwidth = if self.optuna_bandwidth {
            Bandwidth::Optuna
        } else {
            Bandwidth::Floor(sigma_floor(n))
        };
        let estimator = ParamEstimator::build_with(
            dist,
            &good,
            &bad,
            self.prior_weight,
            bandwidth,
            self.discrete_kernels,
        );
        let mut rng = candidate_rng(&[(name, dist)], meta);
        let mut best = None;
        for _ in 0..self.ei_candidates {
            let draw = estimator.sample(&mut rng);
            // Preserve the one-dimension accumulation, including signed zero.
            let score = 0.0 + estimator.score_with(draw, self.log_scoring);
            if best
                .as_ref()
                .is_none_or(|&(best_score, _)| score > best_score)
            {
                best = Some((score, draw));
            }
        }
        match best {
            Some((_, draw)) => draw_to_value(dist, draw),
            None => Self::uniform(meta, name, dist),
        }
    }

    /// Models one group of parameters jointly and returns their values.
    ///
    /// Assumes every observation in `group_obs` carries all of `params` and
    /// that there are at least [`startup_trials`](Tpe::startup_trials) completed
    /// ones — the caller checks both.
    fn model_group<T: Borrow<Obs>>(
        &self,
        params: &[Param<'_>],
        mut group_obs: Vec<T>,
        meta: &TrialMeta,
    ) -> Result<Vec<(String, ParamValue)>> {
        // Split by violation, then objective: the best `n_good` are "good",
        // the rest "bad". Every violation is zero unless constraints are on,
        // which leaves the plain objective order.
        let n_ranked = if self.hssp
            && group_obs
                .first()
                .is_some_and(|obs| obs.borrow().losses.len() > 1)
        {
            group_obs
                .iter()
                .filter(|obs| !Borrow::<Obs>::borrow(*obs).pending)
                .count()
        } else {
            group_obs.len()
        };
        let n_good = if self.linear_split {
            linear_split_point(n_ranked)
        } else {
            split_point(n_ranked, self.gamma)
        };
        let (good, bad) = if self.hssp
            && group_obs
                .first()
                .is_some_and(|obs| obs.borrow().losses.len() > 1)
        {
            split_multi_objective(group_obs, n_good)?
        } else {
            group_obs.sort_by(|a, b| {
                let (a, b) = (a.borrow(), b.borrow());
                a.violation
                    .total_cmp(&b.violation)
                    .then(a.loss.total_cmp(&b.loss))
            });
            let bad = group_obs.split_off(n_good);
            (group_obs, bad)
        };

        // With Optuna bandwidths off, the numeric bandwidth floor shrinks as
        // the study accumulates evidence: broad early estimates, sharp late
        // ones (see the module docs). Both `l` and `g` share it so the ratio
        // stays well-conditioned.
        // The default Optuna rule clips each estimator by its own count instead.
        let bandwidth = if self.optuna_bandwidth {
            Bandwidth::Optuna
        } else {
            Bandwidth::Floor(sigma_floor(good.len() + bad.len()))
        };

        // Recency weights are assigned in chronological (trial-number) order,
        // so the newest trials in each set weigh most.
        let (good, good_weights) = if self.hssp
            && good
                .first()
                .is_some_and(|obs| obs.borrow().losses.len() > 1)
        {
            let mut ordered = good;
            ordered.sort_by_key(|obs| obs.borrow().number);
            let weights = vec![1.0; ordered.len()];
            (ordered, weights)
        } else {
            weighted_by_recency(good)
        };
        let (bad, bad_weights) = weighted_by_recency(bad);

        if self.multivariate {
            return self.model_joint(
                params,
                (&good, &good_weights),
                (&bad, &bad_weights),
                bandwidth,
                meta,
            );
        }

        // One estimator pair per parameter, sharing the joint split.
        let mut estimators: Vec<(&str, &Distribution, ParamEstimator)> =
            Vec::with_capacity(params.len());
        for &(name, dist) in params {
            let good_draws = draws_for(name, &good, &good_weights);
            let bad_draws = draws_for(name, &bad, &bad_weights);
            let estimator = ParamEstimator::build_with(
                dist,
                &good_draws,
                &bad_draws,
                self.prior_weight,
                bandwidth,
                self.discrete_kernels,
            );
            estimators.push((name, dist, estimator));
        }

        // Draw candidates from `l`, keep the one maximizing the summed log
        // ratio. The RNG is keyed on the trial number and the group's identity.
        let mut rng = candidate_rng(params, meta);
        let mut best: Option<(f64, Vec<Draw>)> = None;
        for _ in 0..self.ei_candidates {
            let mut score = 0.0;
            let mut draws = Vec::with_capacity(estimators.len());
            for (_, _, estimator) in &estimators {
                let draw = estimator.sample(&mut rng);
                score += estimator.score_with(draw, self.log_scoring);
                draws.push(draw);
            }
            if best
                .as_ref()
                .is_none_or(|(best_score, _)| score > *best_score)
            {
                best = Some((score, draws));
            }
        }

        let chosen = best.map_or_else(Vec::new, |(_, draws)| draws);
        let mut values = Vec::with_capacity(estimators.len());
        for ((name, dist, _), draw) in estimators.iter().zip(chosen) {
            values.push(((*name).to_owned(), draw_to_value(dist, draw)?));
        }
        Ok(values)
    }

    /// The [`with_multivariate`](Tpe::with_multivariate) half of
    /// [`model_group`](Tpe::model_group): one mixture of product kernels over
    /// the good set and one over the bad set, candidates drawn jointly from
    /// `l`, the argmax of `log l − log g` kept.
    ///
    /// Takes the recency-ordered sets and weights the caller already built, and
    /// the same candidate RNG, so the split, the liar and the seeding are the
    /// per-parameter path's.
    fn model_joint<T: Borrow<Obs>>(
        &self,
        params: &[Param<'_>],
        good: (&[T], &[f64]),
        bad: (&[T], &[f64]),
        bandwidth: Bandwidth,
        meta: &TrialMeta,
    ) -> Result<Vec<(String, ParamValue)>> {
        let specs: Vec<DimSpec> = params
            .iter()
            .map(|&(_, dist)| dim_spec(dist, self.discrete_kernels))
            .collect();
        let l = JointParzen::build(
            &specs,
            &joint_rows(params, good.0, good.1),
            self.prior_weight,
            bandwidth,
        );
        let g = JointParzen::build(
            &specs,
            &joint_rows(params, bad.0, bad.1),
            self.prior_weight,
            bandwidth,
        );

        let mut rng = candidate_rng(params, meta);
        let mut best: Option<(f64, Vec<Draw>)> = None;
        // Sharpening refines around the observed optimum, so it stands aside
        // once the space has moved: an open range that grew holds its optimum
        // outside the region observed so far, and narrow kernels would creep
        // toward it instead of jumping.
        let moved = good.0.iter().chain(bad.0).any(|obs| obs.borrow().moved);
        if self.sharpening && !moved {
            // Sharpened twins once the group has the evidence; before that
            // the twins are `l` and `g` themselves.
            let sharpened = (good.0.len() + bad.0.len() >= SHARPEN_AFTER).then(|| {
                let bandwidth = Bandwidth::Sharpened(specs.len());
                (
                    JointParzen::build(
                        &specs,
                        &joint_rows(params, good.0, good.1),
                        self.prior_weight,
                        bandwidth,
                    ),
                    JointParzen::build(
                        &specs,
                        &joint_rows(params, bad.0, bad.1),
                        self.prior_weight,
                        bandwidth,
                    ),
                )
            });
            let (sharp_l, sharp_g) = sharpened.as_ref().map_or((&l, &g), |(l, g)| (l, g));
            for i in 0..self.ei_candidates.saturating_mul(2) {
                let draws = if i % 2 == 0 {
                    l.sample(&mut rng)
                } else {
                    sharp_l.sample(&mut rng)
                };
                let score = sharp_l.log_density(&draws, self.log_scoring)
                    - sharp_g.log_density(&draws, self.log_scoring);
                if best
                    .as_ref()
                    .is_none_or(|(best_score, _)| score > *best_score)
                {
                    best = Some((score, draws));
                }
            }
        } else {
            for _ in 0..self.ei_candidates {
                let draws = l.sample(&mut rng);
                let score = l.log_density(&draws, self.log_scoring)
                    - g.log_density(&draws, self.log_scoring);
                if best
                    .as_ref()
                    .is_none_or(|(best_score, _)| score > *best_score)
                {
                    best = Some((score, draws));
                }
            }
        }

        let chosen = best.map_or_else(Vec::new, |(_, draws)| draws);
        let mut values = Vec::with_capacity(params.len());
        for (&(name, dist), draw) in params.iter().zip(chosen) {
            values.push((name.to_owned(), draw_to_value(dist, draw)?));
        }
        Ok(values)
    }

    /// The uniform draw for a parameter still in its startup phase — exactly
    /// what [`Random`](crate::sampler::Random) would produce.
    fn uniform(meta: &TrialMeta, name: &str, dist: &Distribution) -> Result<ParamValue> {
        Random::new().draw(meta.sampler_seed, name, dist)
    }
}

/// One scalar observation: trial number, violation, loss, and coordinate.
type ScalarObs = (u64, f64, f64, Draw);

/// Chronologically weighted coordinates of an estimator.
type WeightedDraws = Vec<(Draw, f64)>;

/// Selects the exact stable-rank good set, then restores chronological order.
fn scalar_draws(observations: Vec<ScalarObs>, n_good: usize) -> (WeightedDraws, WeightedDraws) {
    // Select only membership: the original index breaks equal-rank ties
    // exactly like the stable objective sort. Estimators consume both
    // sets in trial-number order. Equal-number rows (possible through serde)
    // retain the preceding stable objective order as well.
    let n = observations.len();
    let mut order: Vec<usize> = (0..n).collect();
    if n_good < n {
        order.select_nth_unstable_by(n_good, |&a, &b| {
            observations[a]
                .1
                .total_cmp(&observations[b].1)
                .then(observations[a].2.total_cmp(&observations[b].2))
                .then(a.cmp(&b))
        });
    }
    let mut selected = vec![false; n];
    for &index in &order[..n_good] {
        selected[index] = true;
    }
    let mut good = Vec::with_capacity(n_good);
    let mut bad = Vec::with_capacity(n - n_good);
    for (index, observation) in observations.into_iter().enumerate() {
        if selected[index] {
            good.push(observation);
        } else {
            bad.push(observation);
        }
    }
    // Input is visible trials by number, followed by pending trials by
    // number. Filtering before sorting retains these ordered runs.
    let chronological = |a: &ScalarObs, b: &ScalarObs| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1).then(a.2.total_cmp(&b.2)))
    };
    good.sort_by(chronological);
    bad.sort_by(chronological);
    let draws = |set: &[(u64, f64, f64, Draw)]| {
        set.iter()
            .zip(recency_weights(set.len()))
            .map(|(obs, weight)| (obs.3, weight))
            .collect::<Vec<_>>()
    };
    (draws(&good), draws(&bad))
}

/// A parameter to model: its name and the distribution to model it in.
type Param<'a> = (&'a str, &'a Distribution);

/// One observation feeding the density models.
#[derive(Debug, Clone)]
struct Obs {
    /// The trial number, for recency ordering.
    number: u64,
    /// Direction-normalized objective (smaller is better); the liar's is the
    /// worst observed.
    loss: f64,
    /// Direction-normalized objective vector for the optional MOTPE split.
    losses: Vec<f64>,
    /// Total constraint violation, `0` when feasible or not modelled; the
    /// liar's is the worst observed.
    violation: f64,
    /// This trial's coordinate for each modelled parameter, in the internal
    /// representation.
    coords: BTreeMap<String, Draw>,
    /// Whether this is an imputed running trial rather than a real one.
    pending: bool,
    /// Whether the trial drew a modelled parameter from a distribution other
    /// than the one now modelled — a range that grew or moved since.
    moved: bool,
}

/// A parameter's coordinate in the representation the estimators consume.
#[derive(Debug, Clone, Copy)]
enum Draw {
    /// A numeric parameter's unit coordinate in `[0, 1]`.
    Unit(f64),
    /// A categorical or boolean parameter's choice index.
    Cat(u32),
}

/// A good/bad estimator pair for one parameter.
#[derive(Debug, Clone)]
enum ParamEstimator {
    /// A numeric parameter, modelled by truncated-Gaussian mixtures.
    Numeric {
        /// Density over the good trials.
        good: NumericParzen,
        /// Density over the bad trials.
        bad: NumericParzen,
    },
    /// A categorical or boolean parameter, modelled by weighted categoricals.
    Categorical {
        /// Density over the good trials.
        good: CategoricalParzen,
        /// Density over the bad trials.
        bad: CategoricalParzen,
    },
    /// An integer, stepped, categorical or boolean parameter under
    /// [`with_discrete_kernels`](Tpe::with_discrete_kernels): a one-dimensional
    /// mixture of grid-cell or Aitchison–Aitken kernels.
    Kernel {
        /// Density over the good trials.
        good: JointParzen,
        /// Density over the bad trials.
        bad: JointParzen,
    },
}

impl ParamEstimator {
    /// [`build_with`](Self::build_with) with the default kernels.
    #[cfg(test)]
    fn build(
        dist: &Distribution,
        good: &[(Draw, f64)],
        bad: &[(Draw, f64)],
        prior_weight: f64,
        sigma_min: f64,
    ) -> Self {
        Self::build_with(dist, good, bad, prior_weight, sigma_min, false)
    }

    /// Builds the pair for `dist` from good and bad `(draw, weight)` sets.
    ///
    /// `bandwidth` is the numeric bandwidth rule (ignored for categoricals).
    /// With `discrete_kernels` set, an integer, stepped, categorical or
    /// boolean parameter gets Optuna's grid-cell or Aitchison–Aitken kernels;
    /// a continuous float always gets the default estimator.
    fn build_with(
        dist: &Distribution,
        good: &[(Draw, f64)],
        bad: &[(Draw, f64)],
        prior_weight: f64,
        bandwidth: impl Into<Bandwidth>,
        discrete_kernels: bool,
    ) -> Self {
        let bandwidth = bandwidth.into();
        if discrete_kernels && (categories(dist).is_some() || is_discrete_numeric(dist)) {
            let spec = [dim_spec(dist, true)];
            let rows = |set: &[(Draw, f64)]| -> Vec<(Vec<Draw>, f64)> {
                set.iter()
                    .map(|&(draw, weight)| (vec![draw], weight))
                    .collect()
            };
            return Self::Kernel {
                good: JointParzen::build(&spec, &rows(good), prior_weight, bandwidth),
                bad: JointParzen::build(&spec, &rows(bad), prior_weight, bandwidth),
            };
        }
        if let Some(k) = categories(dist) {
            let g: Vec<(u32, f64)> = good
                .iter()
                .filter_map(|&(d, w)| draw_cat(d).map(|c| (c, w)))
                .collect();
            let b: Vec<(u32, f64)> = bad
                .iter()
                .filter_map(|&(d, w)| draw_cat(d).map(|c| (c, w)))
                .collect();
            Self::Categorical {
                good: CategoricalParzen::build(&g, k, prior_weight),
                bad: CategoricalParzen::build(&b, k, prior_weight),
            }
        } else {
            let g: Vec<(f64, f64)> = good
                .iter()
                .filter_map(|&(d, w)| draw_unit(d).map(|u| (u, w)))
                .collect();
            let b: Vec<(f64, f64)> = bad
                .iter()
                .filter_map(|&(d, w)| draw_unit(d).map(|u| (u, w)))
                .collect();
            Self::Numeric {
                good: NumericParzen::build(&g, prior_weight, bandwidth),
                bad: NumericParzen::build(&b, prior_weight, bandwidth),
            }
        }
    }

    /// Draws a candidate from `l` (the good estimator).
    fn sample(&self, rng: &mut ChaCha8Rng) -> Draw {
        match self {
            Self::Numeric { good, .. } => Draw::Unit(good.sample(rng)),
            Self::Categorical { good, .. } => Draw::Cat(good.sample(rng)),
            Self::Kernel { good, .. } => {
                good.sample(rng).first().copied().unwrap_or(Draw::Unit(0.5))
            }
        }
    }

    /// The linear-sum [`score_with`](Self::score_with), as the default
    /// sampler computes it.
    #[cfg(test)]
    fn score(&self, draw: Draw) -> f64 {
        self.score_with(draw, false)
    }

    /// The acquisition score `log l(x) − log g(x)` at `draw`.
    ///
    /// **Good density in the numerator**: a higher score is a point that looks
    /// more like the good trials and less like the bad ones. Maximizing this is
    /// the whole of TPE; a sign flip here would search *away* from the good
    /// region while still running, which is the classic silent TPE bug this
    /// crate unit-tests against.
    ///
    /// With `log_space` set ([`with_log_scoring`](Tpe::with_log_scoring)) each
    /// density is summed in log space rather than linearly.
    fn score_with(&self, draw: Draw, log_space: bool) -> f64 {
        match (self, draw) {
            (Self::Numeric { good, bad }, Draw::Unit(x)) => {
                if log_space {
                    good.log_density_log_space(x) - bad.log_density_log_space(x)
                } else {
                    good.log_density(x) - bad.log_density(x)
                }
            }
            (Self::Categorical { good, bad }, Draw::Cat(c)) => {
                if log_space {
                    good.log_density_log_space(c) - bad.log_density_log_space(c)
                } else {
                    good.log_density(c) - bad.log_density(c)
                }
            }
            (Self::Kernel { good, bad }, draw) => {
                good.log_density(&[draw], log_space) - bad.log_density(&[draw], log_space)
            }
            // Kind mismatch cannot arise (draws come from this same estimator);
            // scoring it neutrally keeps the function total.
            _ => 0.0,
        }
    }
}

impl super::Sampler for Tpe {
    /// [`with_constraints`](Tpe::with_constraints): only a feasibility-first
    /// split needs the recorded constraint values on its view.
    fn reads_constraints(&self) -> bool {
        self.constraints
    }

    /// The study's declared space, or the intersection of the visible trials'
    /// parameters for a define-by-run study.
    ///
    /// Identical in shape to [`Random`](crate::sampler::Random): a declared
    /// space is returned verbatim, and an inferred one keeps only the
    /// parameters every visible trial recorded compatibly, name-ordered. The
    /// group decomposition then runs inside
    /// [`sample_relative`](crate::sampler::Sampler::sample_relative); for a
    /// co-occurring space it is a single group.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a recorded
    /// parameter name is empty, which no writer of this crate produces, or if
    /// one of the sampler's configuration knobs is invalid.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        self.validate()?;
        match study.space() {
            Some(declared) => Ok(declared.clone()),
            None => intersection_space(study),
        }
    }

    /// Samples the joint space with multivariate, group-decomposed TPE.
    ///
    /// Each co-occurrence group is modelled jointly and the constant liar folds
    /// in the pending trials; a group short of `n_startup_trials` completed
    /// observations (including the whole study during startup) is drawn
    /// uniformly. Every returned value lies in its declared support, because it
    /// is produced through [`Distribution::from_unit`] or a valid choice index.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a declared
    /// distribution is malformed or one of the sampler's configuration knobs
    /// is invalid.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        self.validate()?;
        let mut assignment = Assignment::new();
        if space.is_empty() {
            return Ok(assignment);
        }

        let params: Vec<Param<'_>> = space
            .iter()
            .map(|spec| (spec.name(), spec.distribution()))
            .collect();

        if !self.multivariate
            && let [(name, dist)] = params.as_slice()
            && let Some(direction) = Self::single_direction(study)
        {
            assignment.insert(
                *name,
                self.sample_single(study, direction, trial, name, dist)?,
            );
            return Ok(assignment);
        }

        let observations = match Self::single_direction(study) {
            Some(direction) => self.gather(study, direction, &params),
            None if self.hssp && study.directions().len() > 1 => self.gather_multi(study, &params),
            None => {
                for &(name, dist) in &params {
                    assignment.insert(name, Self::uniform(trial, name, dist)?);
                }
                return Ok(assignment);
            }
        };
        let groups = decompose(&params, study);

        for group in groups {
            let group_params: Vec<Param<'_>> = group
                .iter()
                .filter_map(|name| space.distribution(name).map(|dist| (name.as_str(), dist)))
                .collect();

            let group_obs: Vec<&Obs> = observations
                .iter()
                .filter(|obs| group.iter().all(|name| obs.coords.contains_key(name)))
                .collect();
            let completed = group_obs.iter().filter(|obs| !obs.pending).count();

            if completed < self.startup_trials {
                for &(name, dist) in &group_params {
                    assignment.insert(name, Self::uniform(trial, name, dist)?);
                }
            } else {
                for (name, value) in self.model_group(&group_params, group_obs, trial)? {
                    assignment.insert(name, value);
                }
            }
        }

        Ok(assignment)
    }

    /// Samples one parameter with univariate TPE — the fallback for a parameter
    /// the relative space did not cover, or one outside any joint group.
    ///
    /// Uses the same joint split (by trial objective) and the same constant
    /// liar as the relative path, over the trials that recorded this parameter.
    /// Below the startup threshold it is the uniform
    /// [`Random`](crate::sampler::Random) draw.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `dist` is
    /// malformed or one of the sampler's configuration knobs is invalid.
    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.validate()?;
        let Some(direction) = Self::single_direction(study) else {
            if !self.hssp || study.directions().len() <= 1 {
                return Self::uniform(trial, name, dist);
            }
            let params = [(name, dist)];
            let observations = self.gather_multi(study, &params);
            let completed = observations.iter().filter(|obs| !obs.pending).count();
            if completed < self.startup_trials {
                return Self::uniform(trial, name, dist);
            }
            let mut values = self.model_group(&params, observations, trial)?;
            return values
                .pop()
                .map_or_else(|| Self::uniform(trial, name, dist), |(_, value)| Ok(value));
        };

        if !self.multivariate {
            return self.sample_single(study, direction, trial, name, dist);
        }

        let params = [(name, dist)];
        let observations = self.gather(study, direction, &params);
        let group_obs: Vec<Obs> = observations
            .into_iter()
            .filter(|obs| obs.coords.contains_key(name))
            .collect();
        let completed = group_obs.iter().filter(|obs| !obs.pending).count();

        if completed < self.startup_trials {
            return Self::uniform(trial, name, dist);
        }
        let mut values = self.model_group(&params, group_obs, trial)?;
        // Exactly one parameter was modelled.
        match values.pop() {
            Some((_, value)) => Ok(value),
            None => Self::uniform(trial, name, dist),
        }
    }

    /// A no-op, and deliberately so: TPE holds no persistable state.
    ///
    /// Everything it knows is recomputed from the
    /// [`StudyView`](crate::study::StudyView) each decision, so there is nothing
    /// to write. See the module-level documentation — this is what makes a
    /// journal reopen continue identically.
    ///
    /// # Errors
    ///
    /// Never.
    fn state(&self) -> Result<Option<crate::storage::StateBlob>> {
        Ok(None)
    }

    /// A no-op.
    ///
    /// TPE derives its candidate RNG from
    /// [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed), so
    /// there is no auxiliary randomness for a reseed to move — the same argument
    /// [`Random::reseed`](crate::sampler::Random) documents. Change the study
    /// seed to change what a study samples.
    fn reseed(&self, _seed: u64) {}
}

/// Maps an objective to a loss where **smaller is better**, per direction.
fn normalize_loss(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Minimize => value,
        Direction::Maximize => -value,
    }
}

/// Splits a multi-objective observation set by nondomination rank, with HSSP
/// selecting the required observations from the boundary front.
fn split_multi_objective<T: Borrow<Obs>>(
    mut observations: Vec<T>,
    n_good: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    let completed_indices: Vec<usize> = observations
        .iter()
        .enumerate()
        .filter(|(_, obs)| !Borrow::<Obs>::borrow(*obs).pending)
        .map(|(index, _)| index)
        .collect();
    if n_good == 0 {
        return Ok((Vec::new(), observations));
    }
    if n_good >= completed_indices.len() {
        let (good, bad): (Vec<_>, Vec<_>) = observations
            .drain(..)
            .partition(|obs| !obs.borrow().pending);
        return Ok((good, bad));
    }

    let feasible_indices: Vec<usize> = completed_indices
        .iter()
        .copied()
        .filter(|&index| observations[index].borrow().violation == 0.0)
        .collect();
    let mut infeasible_indices: Vec<usize> = completed_indices
        .iter()
        .copied()
        .filter(|&index| observations[index].borrow().violation > 0.0)
        .collect();
    infeasible_indices.sort_by(|&a, &b| {
        observations[a]
            .borrow()
            .violation
            .total_cmp(&observations[b].borrow().violation)
            .then(
                observations[a]
                    .borrow()
                    .number
                    .cmp(&observations[b].borrow().number),
            )
    });
    let n_feasible_good = n_good.min(feasible_indices.len());

    let dims = observations
        .first()
        .map_or(0, |obs| obs.borrow().losses.len());
    let directions = vec![Direction::Minimize; dims];
    let points: Vec<Point<'_>> = feasible_indices
        .iter()
        .filter_map(|&index| observations.get(index))
        .map(|obs| Point::unconstrained(&obs.borrow().losses))
        .collect();
    let ranks = non_domination_ranks(&points, &directions);

    // Stable index order makes equal rank/front choices independent of how
    // the backing storage delivered completion updates.
    let mut indices: Vec<usize> = (0..feasible_indices.len()).collect();
    indices.sort_by_key(|&local_index| {
        let index = feasible_indices[local_index];
        (
            ranks.get(local_index).copied().unwrap_or(usize::MAX),
            observations[index].borrow().number,
        )
    });
    let mut selected = vec![false; observations.len()];
    let mut count = 0;
    let mut cursor = 0;
    while cursor < indices.len() && count < n_feasible_good {
        let rank = ranks[indices[cursor]];
        let end = indices[cursor..]
            .iter()
            .position(|&index| ranks[index] != rank)
            .map_or(indices.len(), |offset| cursor + offset);
        let front = &indices[cursor..end];
        let take = (n_feasible_good - count).min(front.len());
        if take == front.len() {
            for &local_index in front {
                selected[feasible_indices[local_index]] = true;
            }
            count += take;
        } else {
            let rows = front_losses(&observations, &feasible_indices, front);
            let reference = motpe_reference(&rows, dims);
            for index in hssp(&rows, take, &reference, &directions)? {
                if let Some(&local_index) = front.get(index) {
                    selected[feasible_indices[local_index]] = true;
                }
            }
            count = n_feasible_good;
        }
        cursor = end;
    }

    let infeasible_to_take = n_good.saturating_sub(n_feasible_good);
    for index in infeasible_indices.into_iter().take(infeasible_to_take) {
        selected[index] = true;
    }

    let mut good = Vec::with_capacity(n_good);
    let mut bad = Vec::with_capacity(observations.len().saturating_sub(n_good));
    for (index, observation) in observations.drain(..).enumerate() {
        if selected.get(index).copied().unwrap_or(false) {
            good.push(observation);
        } else {
            bad.push(observation);
        }
    }
    Ok((good, bad))
}

/// Objective rows of a partial front in the same stable selection order.
fn front_losses<T: Borrow<Obs>>(
    observations: &[T],
    feasible_indices: &[usize],
    front: &[usize],
) -> Vec<Vec<f64>> {
    front
        .iter()
        .map(|&local_index| {
            observations[feasible_indices[local_index]]
                .borrow()
                .losses
                .clone()
        })
        .collect()
}

/// Optuna 5's reference point for a loss front: ten percent worse than its
/// componentwise worst value, with the original `EPS` handling at zero.
fn motpe_reference(rows: &[Vec<f64>], dims: usize) -> Vec<f64> {
    let mut worst = vec![f64::NEG_INFINITY; dims];
    for row in rows {
        for (value, maximum) in row.iter().zip(&mut worst) {
            *maximum = maximum.max(*value);
        }
    }
    worst
        .into_iter()
        .map(|value| {
            if value == 0.0 {
                1e-12
            } else {
                (1.1 * value).max(0.9 * value)
            }
        })
        .collect()
}

/// This trial's coordinate for each of `params` it recorded.
fn coords_of(trial: &FrozenTrial, params: &[Param<'_>]) -> BTreeMap<String, Draw> {
    let mut coords = BTreeMap::new();
    for &(name, dist) in params {
        if let Some(value) = trial.params.get(name)
            && let Some(draw) = value_to_draw(dist, value)
        {
            coords.insert(name.to_owned(), draw);
        }
    }
    coords
}

/// Whether `trial` recorded any of `params` under a distribution other than
/// the one modelled now.
fn moved(trial: &FrozenTrial, params: &[Param<'_>]) -> bool {
    params.iter().any(|&(name, dist)| {
        trial
            .distributions
            .get(name)
            .is_some_and(|recorded| recorded != dist)
    })
}

/// Encodes a recorded value into the estimator representation, or `None` if it
/// cannot be placed in `dist` (a drifted bound, a kind mismatch).
fn value_to_draw(dist: &Distribution, value: &ParamValue) -> Option<Draw> {
    if categories(dist).is_some() {
        match value {
            ParamValue::Cat(index) => Some(Draw::Cat(*index)),
            ParamValue::Bool(flag) => Some(Draw::Cat(u32::from(*flag))),
            _ => None,
        }
    } else {
        dist.to_unit(value).ok().map(Draw::Unit)
    }
}

/// Decodes an estimator draw into a support value.
fn draw_to_value(dist: &Distribution, draw: Draw) -> Result<ParamValue> {
    match draw {
        Draw::Unit(u) => dist.from_unit(u),
        Draw::Cat(c) => match dist {
            Distribution::Bool => Ok(ParamValue::Bool(c == 1)),
            _ => Ok(ParamValue::Cat(c)),
        },
    }
}

/// The number of categories if `dist` is categorical or boolean, else `None`.
fn categories(dist: &Distribution) -> Option<u32> {
    match dist {
        Distribution::Cat { choices } => Some(choices.count()),
        Distribution::Bool => Some(2),
        Distribution::Float { .. } | Distribution::Int { .. } => None,
    }
}

/// Whether `dist` is numeric with a finite grid: any integer, or a stepped
/// float.
const fn is_discrete_numeric(dist: &Distribution) -> bool {
    matches!(
        dist,
        Distribution::Int { .. } | Distribution::Float { step: Some(_), .. }
    )
}

/// The kernel a joint mixture uses for `dist`.
fn dim_spec(dist: &Distribution, discrete_kernels: bool) -> DimSpec {
    match categories(dist) {
        Some(count) => DimSpec::Categorical {
            count,
            aitchison_aitken: discrete_kernels,
        },
        None if discrete_kernels && is_discrete_numeric(dist) => DimSpec::Discrete(dist.clone()),
        None => DimSpec::Continuous,
    }
}

/// One `(draws, weight)` row per observation carrying every one of `params`,
/// draws in `params` order, for a [`JointParzen`].
fn joint_rows<T: Borrow<Obs>>(
    params: &[Param<'_>],
    set: &[T],
    weights: &[f64],
) -> Vec<(Vec<Draw>, f64)> {
    set.iter()
        .zip(weights)
        .filter_map(|(obs, &weight)| {
            let draws: Option<Vec<Draw>> = params
                .iter()
                .map(|&(name, _)| obs.borrow().coords.get(name).copied())
                .collect();
            draws.map(|draws| (draws, weight))
        })
        .collect()
}

/// The candidate RNG of one decision, keyed on the trial's sampler seed and
/// the group's first parameter.
fn candidate_rng(params: &[Param<'_>], meta: &TrialMeta) -> ChaCha8Rng {
    let salt = params.first().map_or("__tpe__", |&(name, _)| name);
    rng_from_seed(seed_for_name(
        meta.sampler_seed,
        &format!("__tpe_relative__{salt}"),
    ))
}

/// The unit coordinate of a numeric draw.
const fn draw_unit(draw: Draw) -> Option<f64> {
    match draw {
        Draw::Unit(u) => Some(u),
        Draw::Cat(_) => None,
    }
}

/// The choice index of a categorical draw.
const fn draw_cat(draw: Draw) -> Option<u32> {
    match draw {
        Draw::Cat(c) => Some(c),
        Draw::Unit(_) => None,
    }
}

/// `n_good = ceil(gamma·√n)`, clamped so both sets are non-empty for `n ≥ 2`.
///
/// A `NaN` `gamma` is treated as the default rather than passed through.
/// [`f64::clamp`] returns `NaN` for a `NaN` input, and `NaN as usize` is `0`,
/// so the split would silently be *empty*: `l(x)` would collapse to its prior
/// while `g(x)` kept every observation, and maximizing `log l − log g` would
/// then search **away** from everything the study has learned. That is the
/// failure [`ParamEstimator::score_with`] warns about, reached through a knob whose
/// own documentation promises the value is "clamped into `(0, 1]`" — so make
/// that promise true here, where the clamp actually happens.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "trial counts are far below 2^53 and the value is clamped into [1, n-1] before the cast"
)]
fn split_point(n: usize, gamma: f64) -> usize {
    if n <= 1 {
        return n;
    }
    let gamma = if gamma.is_nan() { DEFAULT_GAMMA } else { gamma };
    let gamma = gamma.clamp(f64::MIN_POSITIVE, 1.0);
    let raw = (gamma * (n as f64).sqrt()).ceil();
    let clamped = raw.clamp(1.0, (n - 1) as f64);
    clamped as usize
}

/// Optuna's `default_gamma`, `n_good = min(ceil(0.1·n), 25)`, clamped so both
/// sets are non-empty for `n ≥ 2`.
const fn linear_split_point(n: usize) -> usize {
    if n <= 1 {
        return n;
    }
    let raw = n.div_ceil(10);
    let capped = if raw < LINEAR_SPLIT_CAP {
        raw
    } else {
        LINEAR_SPLIT_CAP
    };
    if capped < n { capped } else { n - 1 }
}

/// The numeric bandwidth floor for a group of `n` observations.
///
/// Shrinks as `1/n`, clamped into `[0.005, 1]`: with little evidence the
/// estimators stay smooth (a broad minimum bandwidth), and as the study grows
/// they are allowed to sharpen onto a converging cluster. This is an in-house
/// choice — Optuna derives its base bandwidth differently — validated by the
/// quality oracle rather than by matching a formula.
#[allow(
    clippy::cast_precision_loss,
    reason = "trial counts are far below 2^53"
)]
fn sigma_floor(n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    (1.0 / n as f64).clamp(0.005, 1.0)
}

/// Splits observations by trial number (oldest first) and attaches the recency
/// weight ramp Optuna's `default_weights` produces.
fn weighted_by_recency<T: Borrow<Obs>>(mut ordered: Vec<T>) -> (Vec<T>, Vec<f64>) {
    ordered.sort_by_key(|obs| obs.borrow().number);
    let weights = recency_weights(ordered.len());
    (ordered, weights)
}

/// The recency weight ramp: the oldest trials rise linearly from `1/n` to `1`,
/// the newest 25 stay at `1`. Matches Optuna's `default_weights`.
#[allow(
    clippy::cast_precision_loss,
    reason = "trial counts are far below 2^53"
)]
fn recency_weights(n: usize) -> Vec<f64> {
    /// The number of most-recent trials held at full weight.
    const FLAT: usize = 25;
    if n == 0 {
        return Vec::new();
    }
    if n < FLAT {
        return vec![1.0; n];
    }
    let ramp = n - FLAT;
    let start = 1.0 / (n as f64);
    let mut weights = Vec::with_capacity(n);
    for i in 0..ramp {
        // `np.linspace(start, 1.0, ramp)`: a single point is `start`.
        let value = if ramp == 1 {
            start
        } else {
            start + (i as f64 / (ramp as f64 - 1.0)) * (1.0 - start)
        };
        weights.push(value);
    }
    weights.resize(n, 1.0);
    weights
}

/// The `(draw, weight)` pairs of `name` across a weighted observation set.
fn draws_for<T: Borrow<Obs>>(name: &str, set: &[T], weights: &[f64]) -> Vec<(Draw, f64)> {
    set.iter()
        .zip(weights)
        .filter_map(|(obs, &weight)| obs.borrow().coords.get(name).map(|&draw| (draw, weight)))
        .collect()
}

/// Partitions `params` into co-occurrence groups.
///
/// Two parameters share a group exactly when the set of visible trials that
/// recorded them is identical. The result is deterministic: groups are ordered
/// by their (sorted) trial-number signature, parameters within a group keep the
/// order of `params`.
fn decompose(params: &[Param<'_>], study: &StudyView) -> Vec<Vec<String>> {
    // A single parameter forms the only group, whatever its signature.
    if let [(name, _)] = params {
        return vec![vec![(*name).to_owned()]];
    }
    // Signature of each parameter: the visible trial numbers that recorded it.
    let mut groups: BTreeMap<Vec<u64>, Vec<String>> = BTreeMap::new();
    for &(name, _) in params {
        let signature: Vec<u64> = study
            .visible()
            .filter(|trial| trial.params.contains(name))
            .map(|trial| trial.number.get())
            .collect();
        groups.entry(signature).or_default().push(name.to_owned());
    }
    groups.into_values().collect()
}

/// The intersection of the parameter sets of the visible trials — the inferred
/// relative space for a define-by-run study, matching
/// [`Random`](crate::sampler::Random).
fn intersection_space(study: &StudyView) -> Result<SpaceSchema> {
    // The persistent view maintains this same compatible-distribution
    // intersection in trial-number order, including the earliest bounds.
    study.intersection_space()
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod scale_tests;
