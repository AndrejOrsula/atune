//! Persisted CMA-ES state and derived learning constants.

use super::linalg::Decomposition;
use super::settings::{
    Config, MAX_DIMENSION, MAX_POPULATION, MIN_POPULATION, OPTUNA_INITIAL_SIGMA, Settings,
};
use super::warm_start::Estimate;
use super::{helpers, linalg, margin};
use atune_core::error::{Error, Result};
#[cfg(doc)]
use atune_core::sampler::Sampler;
use atune_core::space::{Distribution, SpaceSchema};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The largest number of still-in-flight offspring the sampler tracks.
///
/// One entry per trial that has been sampled and not yet finished, so the live
/// count is bounded by the study's parallelism. The cap exists only so that a
/// pathological study — thousands of trials paused and never resumed, whose
/// [`after_trial`](Sampler::after_trial) therefore never runs — cannot grow the
/// state blob without bound. Reaching it is
/// [`Error::Backpressure`](atune_core::error::Error::Backpressure) rather than
/// eviction: a forgotten offspring is a trial whose result can never rejoin its
/// generation, and a search that has quietly stopped learning is indistinguishable
/// from one that is working.
pub(super) const MAX_PENDING: usize = 4096;

/// The clamp applied to the step size after every update.
///
/// `σ` is a length in the unit hypercube: `1e-12` is far below the point where a
/// study has converged for any practical purpose, and `1e3` is a thousand times
/// the box diameter. The clamp is a guard against a runaway
/// `exp((c_σ/d_σ)(‖p_σ‖/χ_d − 1))`, not a tuning knob — inside it, the standard
/// update is untouched.
pub(super) const SIGMA_MIN: f64 = 1e-12;
/// See [`SIGMA_MIN`].
pub(super) const SIGMA_MAX: f64 = 1e3;

/// The ceiling on the lazy-eigendecomposition interval, in generations.
///
/// A bound rather than a tuning knob: it keeps
/// [`interval_from_rate`]'s conversion provably in range, and a search that
/// went a million generations without refreshing its basis would be broken for
/// reasons this constant cannot fix.
const MAX_EIGEN_INTERVAL: f64 = 1e6;

/// The guard added to `‖C^(−1/2)yᵢ‖²` before the active update divides by it,
/// as the reference implementation does.
pub(super) const ACTIVE_EPS: f64 = 1e-8;

// =========================================================================
// The evolving state (serialized through the sampler state seam)
// =========================================================================

/// One in-flight offspring: the point a trial was asked to evaluate, and the
/// generation whose distribution produced it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Offspring {
    /// The generation the point was drawn in.
    pub(super) generation: u64,
    /// The unit-space coordinates, one per driven parameter.
    pub(super) x: Vec<f64>,
}

/// One scored member of the current generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Scored {
    /// The direction-normalized loss (smaller is better). Always finite.
    pub(super) loss: f64,
    /// The unit-space coordinates that earned it.
    pub(super) x: Vec<f64>,
}

/// The learning rates and weights, all derived from `(dim, lambda)`.
///
/// Recomputed on construction and on restore rather than persisted: they are a
/// pure function of two integers that the blob already carries, so persisting
/// them would be a second source of truth that could disagree with the first.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Constants {
    /// The recombination weights, `mu` of them, summing to 1.
    pub(super) weights: Vec<f64>,
    /// The variance-effective selection mass `μ_eff`.
    pub(super) mu_eff: f64,
    /// Step-size path cumulation `c_σ`.
    pub(super) c_sigma: f64,
    /// Step-size damping `d_σ`.
    pub(super) d_sigma: f64,
    /// Covariance path cumulation `c_c`.
    pub(super) c_c: f64,
    /// Rank-one learning rate `c₁`.
    pub(super) c_1: f64,
    /// Rank-μ learning rate `c_μ`.
    pub(super) c_mu: f64,
    /// `E‖N(0, I)‖`, the expected length of a standard normal vector.
    pub(super) chi_n: f64,
    /// Generations between eigendecompositions (the lazy-update interval).
    pub(super) eigen_interval: u64,
    /// The active update's negative weights for ranks `μ…λ−1` (best first),
    /// empty unless [`Cmaes::with_active`](crate::cmaes::Cmaes::with_active) is on.
    pub(super) negative_weights: Vec<f64>,
    /// `Σⱼ wⱼ` over every weight the covariance update uses: exactly `1` by
    /// default, `1 − α⁻` under the active update.
    pub(super) weight_sum: f64,
}

impl Constants {
    /// Derives every constant from the dimension and population size, exactly as
    /// tabulated in the [module documentation](super), with every opt-in setting
    /// off. The library builds through [`Constants::new_with_settings`]; the
    /// default-settings shorthand is what the unit tests read.
    #[cfg(test)]
    pub(super) fn new(dim: usize, lambda: usize) -> Self {
        Self::new_with_settings(dim, lambda, Settings::default())
    }

    /// The constants under the given opt-in settings (see the [module
    /// documentation](super#opt-in-settings)): separable mode scales `c_μ`, not
    /// `c₁`, by `(d + 2)/3` and decomposes every generation; active mode adds
    /// the negative weights. Margin changes no constant.
    pub(super) fn new_with_settings(dim: usize, lambda: usize, settings: Settings) -> Self {
        // Both are capped (`MAX_DIMENSION`, `MAX_POPULATION`), so `u16` holds
        // them and the conversion to `f64` is exact and lossless.
        let n = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
        let lambda = lambda.clamp(MIN_POPULATION, MAX_POPULATION);
        let lambda_f = f64::from(u16::try_from(lambda).unwrap_or(u16::MAX));
        let mu = (lambda / 2).max(1);
        // Optuna warns and ignores sep-CMA-ES in a one-dimensional space.
        let separable = settings.separable && dim > 1;

        // SepCMA uses ln(μ+1); preserve the historical full-CMA weights on
        // every path except the explicit Optuna-compatible separable mode.
        let weight_base = if separable && settings.optuna_init {
            f64::from(u16::try_from(mu + 1).unwrap_or(u16::MAX))
        } else {
            f64::midpoint(lambda_f, 1.0)
        };
        let weights = recombination_weights(mu, weight_base);
        let sum_squares: f64 = weights.iter().map(|w| w * w).sum();
        let mu_eff = if sum_squares > 0.0 {
            1.0 / sum_squares
        } else {
            1.0
        };

        let (c_sigma, d_sigma, c_c, c_1, c_mu) =
            learning_rates(n, mu_eff, separable, settings.active);
        let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));

        // The standard O(n²)-amortization rule: postpone the O(n³)
        // decomposition for 1/(10·n·(c₁+c_μ)) generations. Small dimensions land
        // on 1 (decompose every generation); it only bites where it matters.
        // Separable mode's "decomposition" is an O(n) square root and runs every
        // generation.
        let rate = 10.0 * n * (c_1 + c_mu);
        let eigen_interval = if separable {
            1
        } else {
            interval_from_rate(rate)
        };

        let (negative_weights, weight_sum) = if settings.active {
            active_weights(lambda, mu, n, mu_eff, c_1, c_mu)
        } else {
            (Vec::new(), 1.0)
        };

        Self {
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
            eigen_interval: eigen_interval.max(1),
            negative_weights,
            weight_sum,
        }
    }
}

fn learning_rates(n: f64, mu_eff: f64, separable: bool, active: bool) -> (f64, f64, f64, f64, f64) {
    let c_sigma = (mu_eff + 2.0) / (n + mu_eff + if separable { 3.0 } else { 5.0 });
    let d_sigma = 1.0 + c_sigma + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0);
    let c_c = if separable {
        4.0 / (n + 4.0)
    } else {
        (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
    };
    // α_cov = 2 throughout, as in the tutorial and the reference.
    let c_1 = 2.0 / ((n + 1.3).powi(2) + mu_eff);
    let full_c_mu =
        (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0).powi(2) + mu_eff));
    let c_mu = full_c_mu.max(0.0);
    let c_mu = separable_c_mu(n, mu_eff, c_1, c_mu, separable);
    let c_mu = if active {
        // Hansen's active CMA-ES reserves 1e-8 headroom for the negative
        // rank-μ weights. The default path retains its historical formula.
        c_mu.min(1.0 - c_1 - 1e-8).max(0.0)
    } else {
        c_mu
    };
    (c_sigma, d_sigma, c_c, c_1, c_mu)
}

fn separable_c_mu(n: f64, mu_eff: f64, c_1: f64, c_mu: f64, separable: bool) -> f64 {
    if !separable {
        return c_mu;
    }
    // Ros & Hansen (2008): a diagonal model has d, not d(d+1)/2, free
    // parameters, so it can learn (d + 2)/3 times faster. Exactly 1 at
    // d = 1, where the two models coincide.
    let factor = (n + 2.0) / 3.0;
    let full = 2.0 / mu_eff / ((n + 2.0_f64.sqrt()).powi(2))
        + (1.0 - 1.0 / mu_eff) * 1.0_f64.min((2.0 * mu_eff - 1.0) / ((n + 2.0).powi(2) + mu_eff));
    // Keep the covariance decay `1 - c₁ - c_μ` non-negative after
    // scaling. pycma bounds its separable rate the same way
    // (`cmu_sep = min(1 - c1_sep, ...)` in `cma/options_parameters.py`);
    // the `cmaes` library's `_sepcma.py` leaves it unbounded, so the
    // two references differ only where this cap binds (large λ).
    (full * factor).min(1.0 - c_1)
}

fn recombination_weights(mu: usize, base: f64) -> Vec<f64> {
    let raw: Vec<f64> = (1..=mu)
        .map(|i| {
            let index = f64::from(u16::try_from(i).unwrap_or(u16::MAX));
            base.ln() - index.ln()
        })
        .collect();
    let sum: f64 = raw.iter().sum();
    raw.iter().map(|weight| weight / sum).collect()
}

/// The active update's negative weights for ranks `μ…λ−1` and the resulting
/// `Σⱼ wⱼ`, per Hansen (2016), eq. 53.
///
/// The raw weights `w'ᵢ = ln((λ+1)/2) − ln i` of ranks past `μ` are zero (the
/// middle rank of an odd `λ`) or negative; the negative ones are scaled to sum
/// to `−α⁻` with
/// `α⁻ = min(1 + c₁/c_μ, 1 + 2μ⁻_eff/(μ_eff + 2), (1 − c₁ − c_μ)/(d·c_μ))`,
/// where `μ⁻_eff = (Σ w'⁻)² / Σ w'⁻²`. The third bound is the one that keeps
/// `C` positive definite. With `c_μ = 0` (`μ_eff = 1`) the rank-μ term is
/// absent and so are the negative weights.
fn active_weights(
    lambda: usize,
    mu: usize,
    n: f64,
    mu_eff: f64,
    c_1: f64,
    c_mu: f64,
) -> (Vec<f64>, f64) {
    let lambda_f = f64::from(u16::try_from(lambda).unwrap_or(u16::MAX));
    let raw: Vec<f64> = (mu + 1..=lambda)
        .map(|i| {
            let i_f = f64::from(u16::try_from(i).unwrap_or(u16::MAX));
            f64::midpoint(lambda_f, 1.0).ln() - i_f.ln()
        })
        .map(|w| w.min(0.0))
        .collect();
    let negative_sum: f64 = raw.iter().map(|w| w.abs()).sum();
    let negative_squares: f64 = raw.iter().map(|w| w * w).sum();
    if c_mu <= 0.0 || negative_sum <= 0.0 || negative_squares <= 0.0 {
        return (vec![0.0; raw.len()], 1.0);
    }
    let mu_eff_minus = negative_sum * negative_sum / negative_squares;
    let alpha_mu = 1.0 + c_1 / c_mu;
    let alpha_mu_eff = 1.0 + 2.0 * mu_eff_minus / (mu_eff + 2.0);
    let alpha_pos_def = (1.0 - c_1 - c_mu) / (n * c_mu);
    let alpha = alpha_mu.min(alpha_mu_eff).min(alpha_pos_def).max(0.0);
    let weights: Vec<f64> = raw.iter().map(|w| alpha * w / negative_sum).collect();
    let sum = 1.0 + weights.iter().sum::<f64>();
    (weights, sum)
}

/// The mutable CMA-ES state, persisted through
/// [`Scope::Sampler`](atune_core::storage::Scope).
///
/// Everything a reopened study needs to continue, and nothing that can be
/// recomputed: the learning rates ([`Constants`]) and `C^(−1/2)` are derived
/// from what is here, so they carry `#[serde(skip)]` and are rebuilt on restore.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct CmaesState {
    /// Whether the first sample has fixed the dimension.
    pub(super) initialised: bool,
    /// The number of driven (continuous) dimensions.
    pub(super) dim: usize,
    /// The driven parameter names, in schema order — the shape identity a
    /// restore is validated against once the live space is known.
    pub(super) driven: Vec<String>,
    /// The population size `λ`.
    pub(super) lambda: usize,
    /// The parent count `μ = ⌊λ/2⌋`.
    pub(super) mu: usize,
    /// The number of completed generations.
    pub(super) generation: u64,
    /// The distribution mean, in unit space.
    pub(super) mean: Vec<f64>,
    /// The step size `σ`.
    pub(super) sigma: f64,
    /// The covariance `C`, row-major `dim × dim`.
    pub(super) cov: Vec<f64>,
    /// The cached eigenvector basis `B`, row-major `dim × dim`.
    pub(super) basis: Vec<f64>,
    /// The cached axis scales `D` (square roots of the eigenvalues).
    pub(super) scales: Vec<f64>,
    /// The step-size evolution path `p_σ`.
    pub(super) p_sigma: Vec<f64>,
    /// The covariance evolution path `p_c`.
    pub(super) p_c: Vec<f64>,
    /// The generation the cached decomposition was taken at.
    pub(super) eigen_generation: u64,
    /// The current generation's scored offspring, in arrival order.
    pub(super) population: Vec<Scored>,
    /// Still-in-flight offspring, `trial number → offspring`.
    pub(super) pending: BTreeMap<u64, Offspring>,
    /// How many degenerate covariances have been reset to the identity.
    pub(super) resets: u64,
    /// The opt-in settings the state was built under. Omitted from the blob
    /// when all are off, so a default blob is unchanged by their existence.
    #[serde(default, skip_serializing_if = "Settings::is_default")]
    pub(super) settings: Settings,
    /// The margin's per-axis scaling `A` (`1` on a continuous axis); empty,
    /// and omitted from the blob, unless [`Cmaes::with_margin`](crate::cmaes::Cmaes::with_margin) is on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) margin_scale: Vec<f64>,
    /// Per driven dimension, the distribution of a discrete axis under margin
    /// (`None` on a continuous one) — refreshed from the live space at every
    /// sample and every tell, never persisted.
    #[serde(skip)]
    pub(super) discrete: Vec<Option<Distribution>>,
    /// `C^(−1/2)`, derived from `basis`/`scales` — never persisted.
    #[serde(skip)]
    pub(super) inv_sqrt: Vec<f64>,
    /// The learning rates, derived from `(dim, lambda)` — never persisted.
    #[serde(skip)]
    pub(super) constants: Option<Constants>,
}

impl CmaesState {
    /// [`CmaesState::initialise`] without a warm start, on first use only — the
    /// unit tests' shorthand for what the first sample does.
    ///
    /// Idempotent: a restored (already initialised) state skips this entirely, so
    /// a reopen keeps exactly the distribution it was handed.
    #[cfg(test)]
    pub(super) fn ensure_initialised(&mut self, config: &Config, driven: &[String]) {
        if self.initialised {
            return;
        }
        self.initialise(config, driven, None);
    }

    /// Fixes the dimension, population and starting distribution — the warm
    /// start's when one is given — and the opt-in settings.
    ///
    /// Called by the first [`sample_relative`](Sampler::sample_relative) only
    /// (`initialised` is checked first), so a restored state keeps exactly the
    /// distribution it was handed.
    pub(super) fn initialise(
        &mut self,
        config: &Config,
        driven: &[String],
        warm: Option<Estimate>,
    ) {
        let dim = driven.len();
        let lambda = config
            .lambda
            .unwrap_or_else(|| super::settings::default_population_size(dim))
            .clamp(MIN_POPULATION, MAX_POPULATION);
        self.dim = dim;
        self.driven = driven.to_vec();
        self.lambda = lambda;
        self.mu = (lambda / 2).max(1);
        self.generation = 0;
        self.mean = vec![0.5; dim];
        self.sigma = if config.settings.optuna_init && !config.sigma0_override {
            OPTUNA_INITIAL_SIGMA.clamp(SIGMA_MIN, SIGMA_MAX)
        } else {
            config.sigma0.clamp(SIGMA_MIN, SIGMA_MAX)
        };
        self.cov = linalg::identity(dim);
        self.basis = linalg::identity(dim);
        self.scales = vec![1.0; dim];
        self.inv_sqrt = linalg::identity(dim);
        self.p_sigma = vec![0.0; dim];
        self.p_c = vec![0.0; dim];
        self.eigen_generation = 0;
        self.population.clear();
        self.pending.clear();
        self.settings = config.settings;
        self.margin_scale = if config.settings.margin {
            vec![1.0; dim]
        } else {
            Vec::new()
        };
        self.discrete.clear();
        self.constants = Some(Constants::new_with_settings(dim, lambda, self.settings));
        self.initialised = true;
        if let Some(warm) = warm
            && warm.mean.len() == dim
            && warm.cov.len() == dim.saturating_mul(dim)
        {
            self.mean = warm.mean;
            self.sigma = warm.sigma.clamp(SIGMA_MIN, SIGMA_MAX);
            self.cov = warm.cov;
            self.sanitize();
            self.refresh_decomposition();
        }
    }

    /// The learning rates, rebuilding them if a restore dropped them.
    pub(super) fn constants(&mut self) -> Constants {
        if self.constants.is_none() {
            self.constants = Some(Constants::new_with_settings(
                self.dim,
                self.lambda,
                self.settings,
            ));
        }
        self.constants
            .clone()
            .unwrap_or_else(|| Constants::new_with_settings(self.dim, self.lambda, self.settings))
    }

    /// Re-reads, from the live space, which driven dimensions are discrete
    /// margin axes. A no-op unless margin is on.
    pub(super) fn refresh_axes(&mut self, space: &SpaceSchema) {
        if !self.settings.margin {
            return;
        }
        self.discrete = self
            .driven
            .iter()
            .map(|name| {
                space
                    .distribution(name)
                    .filter(|dist| !helpers::is_continuous(dist) && margin::is_discrete_axis(dist))
                    .cloned()
            })
            .collect();
    }

    /// The margin's axis scaling `A_i`, `1` when margin is off.
    pub(super) fn axis_scale(&self, i: usize) -> f64 {
        self.margin_scale.get(i).copied().unwrap_or(1.0)
    }

    /// Rejects a live space whose driven parameters are not the ones the state
    /// was built for.
    ///
    /// This is the shape validation a restore cannot do (the framework restores
    /// before any space is known), made at the first moment the live space *is*
    /// known. Adopting a covariance over `["lr", "gamma"]` for a study that now
    /// tunes `["lr", "tau", "gamma"]` would index a two-vector with three
    /// coordinates and mean nothing even if it did not; it is reported, never
    /// guessed at.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] on any disagreement.
    pub(super) fn check_shape(&self, driven: &[String]) -> Result<()> {
        if self.driven == driven && self.dim == driven.len() {
            return Ok(());
        }
        Err(Error::Sampler(format!(
            "cma-es state was built for a different search space (saved {} continuous \
             parameter(s) {:?}, this study declares {} {:?}): the covariance, the evolution \
             paths and the mean are all indexed by that list, so they describe a different \
             search. Reopen the study with the space it was created with, or start a new study",
            self.driven.len(),
            self.driven,
            driven.len(),
            driven,
        )))
    }

    /// Draws one offspring `x = clamp(m + σ·B·D·z)` from `rng`.
    pub(super) fn draw_offspring(&self, rng: &mut ChaCha8Rng) -> Offspring {
        let decomposition = Decomposition {
            basis: self.basis.clone(),
            scales: self.scales.clone(),
            repaired: None,
        };
        let optuna_separable = self.settings.optuna_init && self.settings.separable && self.dim > 1;
        let attempts = if optuna_separable {
            self.dim.saturating_mul(10).saturating_add(1)
        } else {
            1
        };
        let mut last = Vec::new();
        for _ in 0..attempts {
            let z = helpers::standard_normals(rng, self.dim);
            let step = decomposition.transform(self.dim, &z);
            last = (0..self.dim)
                .map(|i| {
                    let mean = self.mean.get(i).copied().unwrap_or(0.5);
                    // `A_i = 1` off margin, and `s · 1.0` is exactly `s`.
                    self.sigma.mul_add(
                        step.get(i).copied().unwrap_or(0.0) * self.axis_scale(i),
                        mean,
                    )
                })
                .collect();
            if !optuna_separable || last.iter().all(|value| (0.0..=1.0).contains(value)) {
                break;
            }
        }
        let x: Vec<f64> = last
            .into_iter()
            .map(|value| {
                // Keep default behavior bit-identical. In opt-in mode this is
                // the fallback after bounded resampling.
                if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.5
                }
            })
            .collect();
        Offspring {
            generation: self.generation,
            x,
        }
    }

    /// Records an in-flight offspring, refusing the draw once the map is at
    /// [`MAX_PENDING`] (see that constant for why it can only bite in a
    /// pathological study).
    ///
    /// # Errors
    ///
    /// [`Error::Backpressure`] when [`MAX_PENDING`] offspring are already in
    /// flight.
    pub(super) fn record_pending(&mut self, trial_number: u64, offspring: Offspring) -> Result<()> {
        if self.pending.len() >= MAX_PENDING && !self.pending.contains_key(&trial_number) {
            return Err(Error::Backpressure(format!(
                "cma-es already holds {MAX_PENDING} in-flight offspring; finish or fail some \
                 before asking for more"
            )));
        }
        self.pending.insert(trial_number, offspring);
        Ok(())
    }

    /// Admits a scored offspring and, when the generation is full, advances it.
    pub(super) fn admit(&mut self, loss: f64, x: Vec<f64>) {
        self.population.push(Scored { loss, x });
        if self.population.len() >= self.lambda {
            self.advance_generation();
        }
    }

    /// Whether this state carries nothing at all — the shape
    /// [`CmaesState::default`] has, and the only shape an `initialised: false`
    /// blob may have.
    pub(super) fn is_blank(&self) -> bool {
        self.dim == 0
            && self.lambda == 0
            && self.mu == 0
            && self.has_no_distribution()
            && self.settings.is_default()
            // `initialise` rebuilds every field above but keeps the reset
            // counter, so a forged count would survive the first sample.
            && self.resets == 0
    }

    fn has_no_distribution(&self) -> bool {
        self.empty_optimizer_state()
            && self.population.is_empty()
            && self.pending.is_empty()
            && self.margin_scale.is_empty()
    }

    fn empty_optimizer_state(&self) -> bool {
        self.driven.is_empty()
            && self.mean.is_empty()
            && self.cov.is_empty()
            && self.basis.is_empty()
            && self.scales.is_empty()
            && self.p_sigma.is_empty()
            && self.p_c.is_empty()
    }

    /// Validates a decoded blob before it is adopted.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] with a message naming the failed check.
    pub(super) fn validate(&mut self, config: &Config) -> Result<()> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));

        // The dimension is checked **before** anything else, including the
        // uninitialised early return below. It is the number every allocation
        // this state implies is sized from — `restore_state` rebuilds
        // `C^(-1/2)` at `dim²` floats through an O(dim³) loop the moment
        // `validate` returns — so a blob that skipped this check could abort the
        // process from an attacker-supplied integer. That is exactly the trap
        // the DEHB review closed for the initialised path and it used to
        // reappear here through the early return.
        if !self.validate_initialization()? {
            return Ok(());
        }
        self.validate_header(config)?;
        if self.eigen_generation > self.generation {
            return fail(&format!(
                "the cached eigendecomposition is stamped at generation {} but only {} \
                 generation(s) have completed: the lazy-update rule refreshes when \
                 `generation - eigen_generation >= interval`, and that saturating \
                 difference is zero until the counter catches up — at u64::MAX it never \
                 does, so `B`, `D` and `C^(-1/2)` would describe the restored covariance \
                 for the rest of the search while `C` itself kept moving",
                self.eigen_generation, self.generation
            ));
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return fail(&format!(
                "step size {} is not finite and positive",
                self.sigma
            ));
        }
        self.validate_shapes()?;
        self.validate_settings_shapes()?;
        self.constants = Some(Constants::new_with_settings(
            dim,
            self.lambda,
            self.settings,
        ));
        Ok(())
    }

    fn validate_initialization(&self) -> Result<bool> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));
        if dim > MAX_DIMENSION || (self.initialised && dim == 0) {
            return fail(&format!("dimension {dim} is outside 1..={MAX_DIMENSION}"));
        }
        if self.initialised {
            return Ok(true);
        }
        // A blob written before the first sample carries no distribution —
        // so it must carry nothing at all. A blob whose `initialised` flag
        // disagrees with its contents is not a state this sampler ever
        // wrote, and the flag is the one field that decides whether the
        // rest is checked; trusting it to be honest about a payload it
        // contradicts is how "there is nothing to check" turns into
        // "nothing was checked".
        if !self.is_blank() {
            return fail(
                "an uninitialised state must be blank (no dimension, no population, no \
                 mean, no covariance, no basis, no scales, no paths, no covariance resets \
                 and nothing in flight), but this one carries a distribution it claims \
                 not to have",
            );
        }
        Ok(false)
    }

    fn validate_header(&self, config: &Config) -> Result<()> {
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));
        let dim = self.dim;
        if self.driven.len() != dim {
            return fail(&format!(
                "{} driven parameter name(s) for {dim} dimension(s)",
                self.driven.len()
            ));
        }
        if !(MIN_POPULATION..=MAX_POPULATION).contains(&self.lambda) {
            return fail(&format!(
                "population size {} is outside {MIN_POPULATION}..={MAX_POPULATION}",
                self.lambda
            ));
        }
        if self.mu == 0 || self.mu > self.lambda || self.mu != (self.lambda / 2).max(1) {
            return fail(&format!(
                "parent count {} does not match floor({}/2)",
                self.mu, self.lambda
            ));
        }
        if let Some(configured) = config.lambda
            && configured != self.lambda
        {
            return fail(&format!(
                "population size {} was saved under a sampler configured for {configured}; the \
                 weights, mu_eff and every learning rate derive from it, so the two are \
                 different searches",
                self.lambda
            ));
        }
        if self.settings != config.settings {
            return fail(&format!(
                "the state was saved under settings {:?} but this sampler is configured with \
                 {:?}; active weights, separable mode, margin and Optuna initialization each define a different \
                 search, so the saved distribution does not describe this one",
                self.settings, config.settings
            ));
        }
        Ok(())
    }

    /// The shape checks the opt-in settings add: margin's axis scaling has one
    /// finite positive entry per dimension (and is absent off margin), and a
    /// separable state's covariance is diagonal with `B = I`.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] with a message naming the failed check.
    pub(super) fn validate_settings_shapes(&self) -> Result<()> {
        self.validate_margin_shape()?;
        self.validate_separable_shape()
    }

    fn validate_margin_shape(&self) -> Result<()> {
        let dim = self.dim;
        if self.settings.margin {
            if self.margin_scale.len() != dim {
                return invalid_state(&format!(
                    "margin_scale has {} entries for {dim} dimension(s)",
                    self.margin_scale.len()
                ));
            }
            if self
                .margin_scale
                .iter()
                .any(|a| !a.is_finite() || *a <= 0.0)
            {
                return invalid_state("a margin axis scale is not finite and strictly positive");
            }
        } else if !self.margin_scale.is_empty() {
            return invalid_state("margin_scale is present but margin is off");
        }
        Ok(())
    }

    fn validate_separable_shape(&self) -> Result<()> {
        let dim = self.dim;
        if self.settings.separable {
            for i in 0..dim {
                for j in 0..dim {
                    if i != j && linalg::at(&self.cov, dim, i, j) != 0.0 {
                        return invalid_state(
                            "a separable covariance has a non-zero off-diagonal entry",
                        );
                    }
                }
            }
            if self.basis != linalg::identity(dim) {
                return invalid_state("a separable state's basis is not the identity");
            }
        }
        Ok(())
    }

    /// The half of [`CmaesState::validate`] that checks every persisted vector
    /// and matrix against the (already bounded) dimension.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] with a message naming the failed check.
    pub(super) fn validate_shapes(&self) -> Result<()> {
        self.validate_vectors()?;
        self.validate_matrices()?;
        self.validate_offspring_shapes()
    }

    fn validate_vectors(&self) -> Result<()> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));

        for (what, vector) in [
            ("mean", &self.mean),
            ("p_sigma", &self.p_sigma),
            ("p_c", &self.p_c),
            ("scales", &self.scales),
        ] {
            if vector.len() != dim {
                return fail(&format!(
                    "{what} has {} entries for {dim} dimension(s)",
                    vector.len()
                ));
            }
            if !linalg::all_finite(vector) {
                return fail(&format!("{what} carries a non-finite entry"));
            }
        }
        if self.scales.iter().any(|s| *s <= 0.0) {
            return fail("an axis scale is not strictly positive");
        }
        Ok(())
    }

    fn validate_matrices(&self) -> Result<()> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));
        let square = dim.saturating_mul(dim);
        for (what, matrix) in [("covariance", &self.cov), ("basis", &self.basis)] {
            if matrix.len() != square {
                return fail(&format!(
                    "{what} has {} entries for a {dim}x{dim} matrix",
                    matrix.len()
                ));
            }
            if !linalg::all_finite(matrix) {
                return fail(&format!("{what} carries a non-finite entry"));
            }
        }
        Ok(())
    }

    fn validate_offspring_shapes(&self) -> Result<()> {
        self.validate_population_shapes()?;
        self.validate_pending_shapes()
    }

    fn validate_population_shapes(&self) -> Result<()> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));
        if self.population.len() > self.lambda {
            return fail(&format!(
                "{} scored offspring for a population of {}",
                self.population.len(),
                self.lambda
            ));
        }
        for member in &self.population {
            if member.x.len() != dim || !linalg::all_finite(&member.x) || !member.loss.is_finite() {
                return fail("a scored offspring is malformed");
            }
        }
        Ok(())
    }

    fn validate_pending_shapes(&self) -> Result<()> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));
        if self.pending.len() > MAX_PENDING {
            return fail(&format!(
                "{} in-flight offspring exceeds the {MAX_PENDING} cap",
                self.pending.len()
            ));
        }
        for offspring in self.pending.values() {
            if offspring.x.len() != dim || !linalg::all_finite(&offspring.x) {
                return fail("an in-flight offspring is malformed");
            }
        }
        Ok(())
    }
}

fn invalid_state(what: &str) -> Result<()> {
    Err(Error::Sampler(format!("cma-es state is invalid: {what}")))
}

/// `max(1, ⌊1/rate⌋)`, the lazy-eigendecomposition interval in generations.
///
/// The result is clamped to `[1, MAX_EIGEN_INTERVAL]` before the conversion, so
/// the cast is provably in range and a `rate` of zero, a negative one or a
/// non-finite one all fall back to "decompose every generation" rather than
/// producing a nonsense interval.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped into [1, MAX_EIGEN_INTERVAL] and floored first, \
              so the conversion is exact and non-negative"
)]
pub(super) fn interval_from_rate(rate: f64) -> u64 {
    if !rate.is_finite() || rate <= 0.0 {
        return 1;
    }
    let raw = (1.0 / rate).floor();
    if !raw.is_finite() || raw < 1.0 {
        return 1;
    }
    raw.min(MAX_EIGEN_INTERVAL) as u64
}
