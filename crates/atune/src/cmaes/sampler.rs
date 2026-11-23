//! CMA-ES public configuration and sampler behavior.

use super::settings::{
    Config, MAX_DIMENSION, MAX_POPULATION, MIN_POPULATION, OPTUNA_INITIAL_SIGMA, Settings,
    WARM_START_ALPHA, WARM_START_GAMMA,
};
use super::state::{CmaesState, SIGMA_MAX, SIGMA_MIN};
use super::{helpers, linalg, margin, warm_start};
use atune_core::error::{Error, Result};
use atune_core::sampler::{Random, Sampler, SamplerState};
use atune_core::seed;
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::storage::StateBlob;
use atune_core::study::StudyView;
use atune_core::trial::{FrozenTrial, TrialMeta};
use std::sync::{Mutex, MutexGuard};

/// The state blob producer tag.
pub(super) const STATE_KIND: &str = "cmaes";
/// The state blob schema version.
pub(super) const STATE_VERSION: u32 = 1;
/// Optuna initialization changes the update equations. A separate version
/// makes older readers reject the state instead of ignoring its new flag.
pub(super) const OPTUNA_STATE_VERSION: u32 = 2;

/// The Covariance Matrix Adaptation Evolution Strategy.
///
/// A stateful [`Sampler`]: it carries a mean, a step size, a covariance matrix
/// and two evolution paths across trials, and persists them through the
/// sampler state seam. See the [module documentation](super) for the algorithm, the
/// constants, the mixed-space rule and the determinism statement.
///
/// ```
/// use atune::cmaes::Cmaes;
///
/// let cmaes = Cmaes::new().with_initial_sigma(0.3);
/// assert_eq!(cmaes.initial_sigma(), 0.3);
/// // Nothing is known about the search distribution until the first sample:
/// // CMA-ES learns its dimension from the study's declared space.
/// assert_eq!(cmaes.generation()?, 0);
/// assert!(cmaes.driven()?.is_empty());
/// # Ok::<(), atune::Error>(())
/// ```
#[derive(Debug)]
pub struct Cmaes {
    /// The immutable configuration.
    pub(super) config: Config,
    /// The evolving state, behind interior mutability so `&self` suffices
    /// (the [`Sampler`] seam is shared across worker threads).
    pub(super) state: Mutex<CmaesState>,
}

impl Default for Cmaes {
    /// [`Cmaes::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Cmaes {
    /// A CMA-ES sampler with the standard defaults: Optuna initialization
    /// ([`with_optuna_init`](Cmaes::with_optuna_init)) **on**, so
    /// `σ₀ = 1/6` and one independent startup trial, the other settings off,
    /// <code>λ = [default_population_size](crate::cmaes::default_population_size)\(d)</code>, the mean at the centre of the
    /// unit hypercube and `C = I`.
    ///
    /// Optuna initialization became the default after the other settings.
    /// `Cmaes::new().with_optuna_init(false)` is the earlier default
    /// (<code>σ₀ = [DEFAULT_INITIAL_SIGMA](crate::cmaes::DEFAULT_INITIAL_SIGMA)</code>), bit for bit, and the only
    /// configuration that restores its version-1 state blobs.
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// assert!(Cmaes::new().optuna_init());
    /// assert!(!Cmaes::new().with_optuna_init(false).optuna_init());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: Config {
                settings: Settings {
                    optuna_init: true,
                    ..Settings::default()
                },
                ..Config::default()
            },
            state: Mutex::new(CmaesState::default()),
        }
    }

    /// Sets the initial step size `σ₀`, in unit-hypercube coordinates.
    ///
    /// A non-finite or non-positive value is refused (the default is kept)
    /// rather than becoming a `NaN` in the first generation; the value is
    /// clamped into the same `[1e-12, 1e3]` guard band every later `σ` is.
    #[must_use]
    pub fn with_initial_sigma(mut self, sigma: f64) -> Self {
        if sigma.is_finite() && sigma > 0.0 {
            self.config.sigma0 = sigma.clamp(SIGMA_MIN, SIGMA_MAX);
            self.config.sigma0_override = true;
        }
        self
    }

    /// Turns Optuna-compatible initialization on or off (on by default).
    ///
    /// On, the first trial is drawn independently while the study has no completed
    /// trial. CMA-ES then uses `σ₀ = 1/6` in unit-hypercube coordinates. With
    /// separable mode, out-of-bounds offspring are resampled up to `10·d` times
    /// before clipping the final candidate. An explicit
    /// [`with_initial_sigma`](Cmaes::with_initial_sigma) still takes precedence.
    /// The setting changes the sampler
    /// identity and cannot be changed when restoring its state. Its snapshots
    /// use version 2 so older readers reject them; with it off every other
    /// setting keeps the existing version-1 format. Off is the earlier
    /// default (<code>σ₀ = [DEFAULT_INITIAL_SIGMA](crate::cmaes::DEFAULT_INITIAL_SIGMA)</code>, no independent startup
    /// trial), which a version-1 blob needs:
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// let legacy = Cmaes::new().with_optuna_init(false);
    /// assert!(!legacy.optuna_init());
    /// assert_eq!(legacy.initial_sigma(), atune::cmaes::DEFAULT_INITIAL_SIGMA);
    /// assert!((Cmaes::new().initial_sigma() - 1.0 / 6.0).abs() < 1e-15);
    /// ```
    #[must_use]
    pub const fn with_optuna_init(mut self, on: bool) -> Self {
        self.config.settings.optuna_init = on;
        self
    }

    /// Overrides the population size `λ`.
    ///
    /// Clamped into <code>[[MIN_POPULATION], [MAX_POPULATION]]</code>. A larger `λ`
    /// buys global search power at the cost of a slower convergence rate — the
    /// IPOP/BIPOP restart strategies exist to schedule that trade-off and are
    /// deliberately **not** implemented here.
    ///
    /// Setting this also makes the population size part of the sampler's
    /// identity: [`restore_state`](Sampler::restore_state) refuses a blob saved
    /// under a different `λ`, because the weights, `μ_eff` and every learning
    /// rate derived from it describe a different search.
    #[must_use]
    pub fn with_population_size(mut self, lambda: usize) -> Self {
        self.config.lambda = Some(lambda.clamp(MIN_POPULATION, MAX_POPULATION));
        self
    }

    /// Turns the **active** covariance update on or off (off by default).
    ///
    /// Active CMA-ES (Jastrebski & Arnold, *Improving Evolution Strategies
    /// through Active Covariance Matrix Adaptation*, CEC 2006) also learns from
    /// the *worst* offspring: the weight vector extends to all `λ` ranks with
    /// negative weights for the bottom half, and the covariance update
    /// actively shrinks variance along directions that produced bad steps. The
    /// weights and the positive-definiteness rescaling are Hansen's tutorial
    /// (2016), eqs. 46–53, the default weights of the `cmaes` package Optuna's
    /// `CmaEsSampler` builds. The mean, both evolution paths and `σ` use only
    /// the positive weights and are unchanged. See the [module
    /// documentation](super#opt-in-settings).
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// let cmaes = Cmaes::new().with_active(true);
    /// assert!(cmaes.active());
    /// assert!(!Cmaes::new().active());
    /// ```
    #[must_use]
    pub const fn with_active(mut self, on: bool) -> Self {
        self.config.settings.active = on;
        self
    }

    /// Turns **separable** mode (sep-CMA-ES) on or off (off by default).
    ///
    /// Ros & Hansen, *A Simple Modification in CMA-ES Achieving Linear Time and
    /// Space Complexity*, PPSN 2008: the covariance is constrained to be
    /// diagonal and its rank-μ learning rate `c_μ` is multiplied by
    /// `(d + 2)/3`, so it adapts faster on separable problems and never needs an
    /// eigendecomposition. `c₁` keeps the full model's rank-one rate, as the
    /// reference `cmaes` library's `SepCMA` does. Optuna's `use_separable_cma=True`.
    /// One departure, as pycma does: the scaled `c_μ` is capped at `1 − c₁`,
    /// so the covariance decay stays non-negative. The two match wherever the
    /// cap does not bind; it binds only for large populations relative to `d`.
    /// See the [module documentation](super#opt-in-settings).
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when `on` and [`with_margin`](Cmaes::with_margin) or
    /// [`with_warm_start`](Cmaes::with_warm_start) is already set: Optuna does
    /// not support either combination, and neither does this sampler.
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// let cmaes = Cmaes::new().with_separable(true)?;
    /// assert!(cmaes.separable());
    /// // Margin cannot be added to separable mode (nor the other way round).
    /// cmaes.with_margin(true).expect_err("margin cannot be added to separable mode");
    /// # Ok::<(), atune::Error>(())
    /// ```
    pub fn with_separable(mut self, on: bool) -> Result<Self> {
        if on && self.config.settings.margin {
            return Err(incompatible("with_margin", "with_separable"));
        }
        if on && self.config.warm_start.is_some() {
            return Err(incompatible("with_warm_start", "with_separable"));
        }
        self.config.settings.separable = on;
        Ok(self)
    }

    /// Turns **CMA-ES with margin** on or off (off by default).
    ///
    /// Hamano, Saito, Nomura & Shirakawa, *CMA-ES with Margin:
    /// Lower-Bounding Marginal Probability for Mixed-Integer Black-Box
    /// Optimization*, GECCO 2022; Optuna's `with_margin=True`. Integer axes
    /// and stepped float axes join the CMA-ES-driven dimensions, and after
    /// every generation the probability of sampling outside the mean's cell on
    /// each of them is kept at or above `α = 1/(d·λ)`, so a discrete parameter
    /// cannot freeze while the continuous ones converge. Categoricals and
    /// booleans stay independent draws. See the [module
    /// documentation](super#opt-in-settings).
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when `on` and
    /// [`with_separable`](Cmaes::with_separable) is already set (Optuna's
    /// restriction).
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// let cmaes = Cmaes::new().with_margin(true)?.with_active(true);
    /// assert!(cmaes.margin() && cmaes.active());
    /// # Ok::<(), atune::Error>(())
    /// ```
    pub fn with_margin(mut self, on: bool) -> Result<Self> {
        if on && self.config.settings.separable {
            return Err(incompatible("with_separable", "with_margin"));
        }
        self.config.settings.margin = on;
        Ok(self)
    }

    /// **Warm starts** the search from a related study's trials (WS-CMA-ES).
    ///
    /// Nomura, Watanabe, Akimoto, Ozaki & Onishi, *Warm Starting CMA-ES for
    /// Hyperparameter Optimization*, AAAI 2021; Optuna's `source_trials`. The
    /// completed single-objective trials with a finite value are kept; at the
    /// first sample, those whose parameter and recorded-distribution name sets
    /// exactly match the live search space and whose values fit its support are
    /// ranked under the live study's direction, and
    /// the best [`WARM_START_GAMMA`] of them give the initial mean, step size
    /// and covariance (see the [module documentation](super#opt-in-settings)),
    /// replacing the box centre, [`with_initial_sigma`](Cmaes::with_initial_sigma)
    /// and `C = I`.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when [`with_separable`](Cmaes::with_separable) is
    /// already set (Optuna's restriction), or when no trial is completed with
    /// one finite objective value. Too few *matching* sources is only known
    /// once the space is, and is an [`Error::Sampler`] from the first sample.
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    /// use atune::id::{StudyId, TrialId, TrialNumber};
    /// use atune::{FrozenTrial, ParamValue, TrialState};
    ///
    /// // Twenty finished trials of an earlier study over `x`.
    /// let sources = (0..20_u32).map(|n| {
    ///     let (id, number) = (TrialId::new(n.into()), TrialNumber::new(n.into()));
    ///     let mut trial = FrozenTrial::new(id, number, StudyId::new(1), 0);
    ///     let x = f64::from(n) / 20.0;
    ///     trial.state = TrialState::Complete;
    ///     trial.params.insert("x", ParamValue::F64(x));
    ///     trial.distributions.insert(
    ///         "x".into(),
    ///         atune::space::Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    ///     );
    ///     trial.values = Some(vec![x * x]);
    ///     trial
    /// });
    /// let cmaes = Cmaes::new().with_warm_start(sources)?;
    /// assert!(cmaes.warm_started());
    /// # Ok::<(), atune::Error>(())
    /// ```
    pub fn with_warm_start<I>(mut self, trials: I) -> Result<Self>
    where
        I: IntoIterator<Item = FrozenTrial>,
    {
        if self.config.settings.separable {
            return Err(incompatible("with_separable", "with_warm_start"));
        }
        let sources = warm_start::sources(trials);
        if sources.is_empty() {
            return Err(Error::Sampler(
                "cma-es warm start needs at least one completed source trial with a single \
                 finite objective value"
                    .into(),
            ));
        }
        self.config.warm_start = Some(sources);
        Ok(self)
    }

    /// The configured initial step size `σ₀`.
    #[must_use]
    pub const fn initial_sigma(&self) -> f64 {
        if self.config.settings.optuna_init && !self.config.sigma0_override {
            OPTUNA_INITIAL_SIGMA
        } else {
            self.config.sigma0
        }
    }

    /// Whether the active covariance update is on ([`Cmaes::with_active`]).
    #[must_use]
    pub const fn active(&self) -> bool {
        self.config.settings.active
    }

    /// Whether separable mode is on ([`Cmaes::with_separable`]).
    #[must_use]
    pub const fn separable(&self) -> bool {
        self.config.settings.separable
    }

    /// Whether Optuna-compatible initialization is on.
    #[must_use]
    pub const fn optuna_init(&self) -> bool {
        self.config.settings.optuna_init
    }

    /// Whether CMA-ES with margin is on ([`Cmaes::with_margin`]).
    #[must_use]
    pub const fn margin(&self) -> bool {
        self.config.settings.margin
    }

    /// Whether the search warm starts from source trials
    /// ([`Cmaes::with_warm_start`]).
    #[must_use]
    pub const fn warm_started(&self) -> bool {
        self.config.warm_start.is_some()
    }

    /// The number of completed generations.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    pub fn generation(&self) -> Result<u64> {
        Ok(self.lock_state()?.generation)
    }

    /// The current step size `σ`, or `None` before the first sample.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    pub fn sigma(&self) -> Result<Option<f64>> {
        let state = self.lock_state()?;
        Ok(state.initialised.then_some(state.sigma))
    }

    /// The distribution mean in **unit-hypercube** coordinates, in the order of
    /// [`driven`](Cmaes::driven); `None` before the first sample.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    pub fn mean(&self) -> Result<Option<Vec<f64>>> {
        let state = self.lock_state()?;
        Ok(state.initialised.then(|| state.mean.clone()))
    }

    /// The covariance matrix `C` as `dim` rows of `dim` entries, in the order of
    /// [`driven`](Cmaes::driven); `None` before the first sample.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    pub fn covariance(&self) -> Result<Option<Vec<Vec<f64>>>> {
        let state = self.lock_state()?;
        if !state.initialised {
            return Ok(None);
        }
        let dim = state.dim;
        Ok(Some(
            (0..dim)
                .map(|i| {
                    (0..dim)
                        .map(|j| linalg::at(&state.cov, dim, i, j))
                        .collect()
                })
                .collect(),
        ))
    }

    /// The population size `λ`, or `None` before the first sample fixes the
    /// dimension.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    pub fn population_size(&self) -> Result<Option<usize>> {
        let state = self.lock_state()?;
        Ok(state.initialised.then_some(state.lambda))
    }

    /// The names of the parameters CMA-ES drives, in schema order.
    ///
    /// Empty before the first sample. Everything in the study's space that is
    /// *not* here is drawn independently — see the [module
    /// documentation](super)'s mixed-space rule.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    pub fn driven(&self) -> Result<Vec<String>> {
        Ok(self.lock_state()?.driven.clone())
    }

    /// How many times a degenerate covariance has been reset to the identity.
    ///
    /// Zero on any healthy search. A non-zero count means the eigendecomposition
    /// could not be trusted (non-convergence, or a spectrum that collapsed) and
    /// the recovery documented in the [module documentation](super) fired — the
    /// alternative would have been a `NaN` in the persisted state or a panic on
    /// a library path, and both are forbidden.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    pub fn covariance_resets(&self) -> Result<u64> {
        Ok(self.lock_state()?.resets)
    }

    /// Locks the interior state, mapping a poisoned lock to a sampler error
    /// rather than panicking.
    fn lock_state(&self) -> Result<MutexGuard<'_, CmaesState>> {
        self.state
            .lock()
            .map_err(|_| Error::Sampler("cma-es state lock was poisoned".into()))
    }

    /// Whether this sampler drives `dist` with the search distribution:
    /// every continuous axis, plus — under [`Cmaes::with_margin`] — every
    /// integer or stepped axis with at least two support points.
    fn drives(&self, dist: &Distribution) -> bool {
        helpers::is_continuous(dist)
            || (self.config.settings.margin
                && (margin::is_discrete_axis(dist) || margin::is_log_axis(dist)))
    }

    /// The driven parameter names of `space`, in schema order, validated
    /// against the dimension cap.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the space has no driven dimension at all, or
    /// more than [`MAX_DIMENSION`] of them.
    fn driven_names(&self, space: &SpaceSchema) -> Result<Vec<String>> {
        let names: Vec<String> = space
            .iter()
            .filter(|spec| self.drives(spec.distribution()))
            .map(|spec| spec.name().to_owned())
            .collect();
        if names.is_empty() && self.config.settings.margin {
            return Err(Error::Sampler(format!(
                "cma-es with margin has no dimension to adapt: none of the {} declared \
                 parameter(s) is a float range with high > low or an integer or stepped range \
                 with two or more values. Categoricals and booleans are drawn independently; use \
                 Tpe (which models every kind) or Random for this space",
                space.len()
            )));
        }
        if names.is_empty() {
            return Err(Error::Sampler(format!(
                "cma-es has no continuous dimension to adapt: none of the {} declared \
                 parameter(s) is an unstepped float range with high > low. CMA-ES adapts the \
                 covariance of a continuous Gaussian; on a categorical, boolean, integer or \
                 stepped axis the objective is piecewise constant and there is nothing to \
                 learn. Use Tpe (which models every kind) or Random for this space",
                space.len()
            )));
        }
        if names.len() > MAX_DIMENSION {
            return Err(Error::Sampler(format!(
                "cma-es refuses {} continuous dimensions (the cap is {MAX_DIMENSION}): the \
                 covariance is O(d^2) state that the study loop rewrites after every trial, \
                 and its eigendecomposition is O(d^3). Above the cap a diagonal variant \
                 (sep-CMA-ES, VD-CMA) is the right algorithm, not a larger state blob",
                names.len()
            )));
        }
        Ok(names)
    }
}

impl Cmaes {
    fn sample_startup(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Option<Assignment>> {
        // Optuna's startup threshold counts successfully completed trials.
        // Keep this before CMA-ES initialization so the startup sample does
        // not enter its first population.
        if !(self.config.settings.optuna_init
            && study.completed().next().is_none()
            && !self.lock_state()?.initialised)
        {
            return Ok(None);
        }
        let mut assignment = Assignment::new();
        for spec in space {
            assignment.insert(
                spec.name(),
                Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?,
            );
        }
        Ok(Some(assignment))
    }

    fn sample_offspring(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
        driven: &[String],
    ) -> Result<super::state::Offspring> {
        let mut state = self.lock_state()?;
        if !state.initialised {
            let warm = self.warm_start(study, space, driven)?;
            state.initialise(&self.config, driven, warm);
        }
        state.check_shape(driven)?;
        state.refresh_axes(space);
        let mut rng = seed::rng_from_seed(seed::seed_for_name(trial.sampler_seed, STATE_KIND));
        let offspring = state.draw_offspring(&mut rng);
        state.record_pending(trial.number.get(), offspring.clone())?;
        Ok(offspring)
    }

    fn warm_start(
        &self,
        study: &StudyView,
        space: &SpaceSchema,
        driven: &[String],
    ) -> Result<Option<warm_start::Estimate>> {
        let Some(sources) = &self.config.warm_start else {
            return Ok(None);
        };
        let [direction] = study.directions() else {
            return Err(Error::Sampler(
                "cma-es warm start needs a single-objective study".into(),
            ));
        };
        Ok(Some(warm_start::estimate(
            sources,
            space,
            driven,
            *direction,
            WARM_START_GAMMA,
            WARM_START_ALPHA,
        )?))
    }

    fn assignment_from_offspring(
        &self,
        trial: &TrialMeta,
        space: &SpaceSchema,
        offspring: &super::state::Offspring,
    ) -> Result<Assignment> {
        let mut assignment = Assignment::new();
        let mut next = 0usize;
        for spec in space {
            let value = if self.drives(spec.distribution()) {
                let coord = offspring.x.get(next).copied().unwrap_or(0.5);
                next += 1;
                spec.distribution().from_unit(coord)?
            } else {
                Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?
            };
            assignment.insert(spec.name(), value);
        }
        Ok(assignment)
    }
}

impl Sampler for Cmaes {
    /// The study's declared space, verbatim.
    ///
    /// CMA-ES evolves a fixed-dimension distribution, so it wants a declared
    /// [`SpaceSchema`]. A define-by-run study (no declared space) yields an
    /// empty relative space, which routes every parameter through
    /// [`sample_independent`](Sampler::sample_independent)'s uniform fallback —
    /// the same stance [`Dehb`](crate::Dehb) takes, for the same reason.
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
    }

    /// Draws one offspring `x = m + σ·B·D·z` and turns it into an assignment.
    ///
    /// The driven coordinates come from the offspring; every other parameter is
    /// drawn independently (see the [module documentation](super)). Every
    /// returned value lies in its declared support: it is produced through
    /// [`Distribution::from_unit`](atune_core::space::Distribution::from_unit)
    /// of a coordinate clamped into `[0, 1]`, so
    /// [`contains`](atune_core::space::Distribution::contains) holds for every
    /// kind — log, stepped, integral, categorical, boolean.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the space has no continuous dimension, has more
    /// than [`MAX_DIMENSION`] of them, when the live space's driven parameters
    /// disagree with the restored state's (the shape check the DEHB review asked
    /// for, made at the first moment the live space is known), or when the state
    /// lock is poisoned; under [`Cmaes::with_warm_start`], also when the
    /// first sample finds too few compatible source trials or the study is
    /// multi-objective. [`Error::InvalidSpace`] if a declared distribution is
    /// malformed.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        if space.is_empty() {
            return Ok(Assignment::new());
        }
        let driven = self.driven_names(space)?;
        if let Some(assignment) = self.sample_startup(study, trial, space)? {
            return Ok(assignment);
        }
        let offspring = self.sample_offspring(study, trial, space, &driven)?;
        self.assignment_from_offspring(trial, space, &offspring)
    }

    /// The uniform draw for a parameter the relative space did not cover, and
    /// the draw every non-continuous parameter uses — keyed on
    /// `(sampler seed, name)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `dist` is malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    /// Admits the finished trial's offspring to the current generation and, when
    /// the generation is full, runs the update.
    ///
    /// The trial's in-flight offspring is taken **unconditionally and first**, so
    /// every path out of this method releases it and the pending map cannot grow
    /// with trials that ended without contributing (the leak a review
    /// found in DEHB). The offspring then joins the generation only if all of
    /// the following hold; otherwise it is dropped, which is never an error:
    ///
    /// - it belongs to the **current** generation. An offspring drawn before a
    ///   generation boundary and told after it was sampled from a distribution
    ///   that no longer exists; scoring it against the new one would attribute a
    ///   fitness to the wrong `N(m, σ²C)`. Unreachable under a single worker.
    /// - the study is single-objective and the trial carries a value;
    /// - the loss is **finite**. `NaN` is the diverged run and `±∞` the standard
    ///   report of a blown-up configuration; either would propagate through the
    ///   weighted recombination into the mean, the paths and the covariance, and
    ///   from there into the JSON state blob, which then refuses to encode
    ///   it. Refusing it here is what makes the module's "nothing
    ///   non-finite reaches the blob" true at the source rather than only at the
    ///   sanitizer.
    /// - the trial **evaluated the driven coordinates that were bred**. The study
    ///   loop samples every trial, including one created from a
    ///   [`TrialTemplate`](atune_core::trial::TrialTemplate) (enqueued, retried
    ///   or forked by PBT) whose fixed values then override the drawn ones —
    ///   DEHB's poisoned-population bug. The check re-derives each driven value
    ///   forward through `from_unit` (exact: the same pure function on the same
    ///   input, where `to_unit` would need a tolerance) and compares it to the
    ///   record. Non-driven parameters are deliberately **not** compared: they
    ///   are not part of the distribution CMA-ES adapts, so an override there
    ///   leaves the fitness a perfectly valid sample of the driven coordinates.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        let mut state = self.lock_state()?;
        let Some(offspring) = state.pending.remove(&trial.number.get()) else {
            return Ok(());
        };
        if offspring.generation != state.generation {
            return Ok(());
        }
        let Some(value) = trial.single_objective_value() else {
            return Ok(());
        };
        let [direction] = study.directions() else {
            return Ok(());
        };
        let loss = helpers::normalize_loss(value, *direction);
        if !loss.is_finite() {
            return Ok(());
        }
        let Some(space) = study.space() else {
            return Ok(());
        };
        if !evaluated_the_bred_coordinates(space, &trial.params, &state.driven, &offspring.x) {
            return Ok(());
        }
        state.refresh_axes(space);
        state.admit(loss, offspring.x);
        Ok(())
    }

    /// The whole CMA-ES machine as a versioned blob — mean, `σ`, `C`, the cached
    /// `B`/`D`, both evolution paths, the generation counter, the current
    /// generation's scored offspring and the in-flight offspring map.
    ///
    /// `C^(−1/2)` is deliberately **not** persisted: it is an exact function of
    /// `B` and `D` through this crate's own loops, so recomputing it on restore
    /// is bit-identical and saves a `dim²` block in a blob the loop rewrites
    /// after every trial.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned;
    /// [`Error::Storage`] if the state cannot be
    /// serialized.
    fn state(&self) -> Result<Option<SamplerState>> {
        let state = self.lock_state()?;
        // An initialized machine owns its equations even if a builder is
        // later applied to the live sampler's configuration, so its own
        // setting picks the version and the configuration it ran under can
        // restore it; a blank machine follows the configuration.
        let optuna_init = if state.initialised {
            state.settings.optuna_init
        } else {
            self.optuna_init()
        };
        let version = if optuna_init {
            OPTUNA_STATE_VERSION
        } else {
            STATE_VERSION
        };
        Ok(Some(StateBlob::encode(STATE_KIND, version, &*state)?))
    }

    /// Rebuilds the CMA-ES machine from a persisted blob so a reopened study
    /// continues identically.
    ///
    /// This is the seam CMA-ES exists to test: the covariance and the evolution
    /// paths are accumulated history that **cannot** be recomputed from the trial
    /// record, so a resume that lost them would keep running and silently search
    /// a different landscape.
    ///
    /// The blob is validated before it is adopted — never trusted (the second
    /// trap the DEHB review left behind). Everything checkable without the
    /// live space is checked here: the producer and version, the **dimension**
    /// (bounded by [`MAX_DIMENSION`] *before* any other branch, because it is
    /// what every allocation below is sized from), the structural consistency of
    /// every persisted vector against that dimension,
    /// <code>2 ≤ μ·2 ≤ λ ≤ [MAX_POPULATION]</code>, a strictly positive finite `σ`,
    /// strictly positive axis scales, that every float is finite, that the
    /// cached eigendecomposition is not stamped in the *future* of the
    /// generation counter (which would freeze the lazy update and leave `B`,
    /// `D` and `C^(−1/2)` describing a covariance that kept moving), that a blob
    /// claiming to be **uninitialised** really is blank rather than carrying a
    /// distribution the flag would have exempted from every check, and that the
    /// recorded `λ` matches an explicitly configured one, and that the opt-in
    /// settings (active, separable, margin, Optuna initialization) match the configured ones, with
    /// margin's axis scaling and separable mode's diagonal covariance shaped
    /// accordingly. The one thing that
    /// cannot be checked here is the identity of the **driven parameters**,
    /// because the framework restores state before any space is known; that
    /// check runs at the first
    /// [`sample_relative`](Sampler::sample_relative) instead, and is equally a
    /// typed [`Error::Sampler`].
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] if the blob is not a CMA-ES blob of a known
    /// version. [`Error::Sampler`] if it is a CMA-ES blob of the *other* known
    /// version, which is a configuration mismatch (a version-1 blob, the legacy
    /// initialization, restores only into
    /// [`with_optuna_init(false)`](Cmaes::with_optuna_init), and the error says
    /// so), fails any structural check, contradicts an explicitly configured
    /// population size, or the lock is poisoned.
    /// [`Error::Storage`] if the payload cannot be
    /// decoded at all.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        let version = if self.optuna_init() {
            OPTUNA_STATE_VERSION
        } else {
            STATE_VERSION
        };
        validate_blob_version(blob, version)?;
        blob.ensure_schema(STATE_KIND, version, "sampler state")?;
        let mut restored: CmaesState = blob.decode()?;
        restored.validate(&self.config)?;
        // `C^(-1/2)` is derived, not persisted; rebuild it before the state goes
        // live so no sampling path can meet an empty one.
        restored.inv_sqrt = linalg::inv_sqrt(&restored.basis, &restored.scales, restored.dim);
        let mut state = self.lock_state()?;
        *state = restored;
        Ok(())
    }

    /// A no-op: CMA-ES's randomness is keyed on
    /// [`TrialMeta::sampler_seed`](atune_core::trial::TrialMeta::sampler_seed)
    /// and the study seed, so there is no auxiliary stream for a reseed to move —
    /// the same argument [`Tpe`](crate::Tpe) and [`Dehb`](crate::Dehb) document.
    fn reseed(&self, _seed: u64) {}
}

fn validate_blob_version(blob: &SamplerState, version: u32) -> Result<()> {
    // The two known versions are the two initializations, whose update
    // equations differ: adopting one under the other would silently
    // continue a different search, so the refusal names the builder that
    // restores it. That is a configuration mismatch, not foreign data, so
    // it stays a sampler error; anything else is incompatible state.
    if blob.kind == STATE_KIND && blob.version != version {
        let builder = match blob.version {
            STATE_VERSION => Some("Cmaes::new().with_optuna_init(false)"),
            OPTUNA_STATE_VERSION => Some("Cmaes::new().with_optuna_init(true)"),
            _ => None,
        };
        if let Some(builder) = builder {
            return Err(Error::Sampler(format!(
                "cma-es cannot restore a {STATE_KIND}/v{} state blob into a sampler expecting \
                     {STATE_KIND}/v{version}: v{STATE_VERSION} is the legacy initialization and \
                     v{OPTUNA_STATE_VERSION} Optuna initialization (the default); restore it with \
                     {builder}",
                blob.version
            )));
        }
    }
    Ok(())
}

/// The typed refusal of a setting combination Optuna does not support either.
fn incompatible(set: &str, requested: &str) -> Error {
    Error::Sampler(format!(
        "cma-es cannot combine `{set}` with `{requested}`: margin and warm start are defined \
         for the full covariance, and separable mode keeps only its diagonal (Optuna's \
         CmaEsSampler refuses the same combinations)"
    ))
}

/// Whether the driven coordinates a finished trial actually evaluated are the
/// ones its offspring carried.
///
/// The offspring's `x` is one unit coordinate per driven parameter, in the order
/// of [`CmaesState::driven`], and
/// [`sample_relative`](Sampler::sample_relative) turned each into the value the
/// study loop wrote to storage. Mapping the coordinate *forward* again and
/// comparing the resulting [`ParamValue`]s is an **exact** equality test — it
/// re-runs the same pure function on the same input — where comparing unit
/// coordinates would need a tolerance, because `to_unit ∘ from_unit` is not the
/// identity for every support.
///
/// `false` — drop the offspring, score nothing — when the shape disagrees, a
/// driven parameter is missing from the record or from the space, its
/// distribution can no longer map the coordinate, or any value differs.
fn evaluated_the_bred_coordinates(
    space: &SpaceSchema,
    params: &Assignment,
    driven: &[String],
    x: &[f64],
) -> bool {
    if driven.len() != x.len() {
        return false;
    }
    driven.iter().enumerate().all(|(k, name)| {
        let (Some(dist), Some(recorded), Some(coord)) =
            (space.distribution(name), params.get(name), x.get(k))
        else {
            return false;
        };
        dist.from_unit(*coord).is_ok_and(|bred| bred == *recorded)
    })
}
