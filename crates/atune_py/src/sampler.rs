//! The opaque sampler handle and its `atune.samplers` factories.
//!
//! `create_study(sampler=...)` takes an opaque [`Sampler`] handle. The
//! define-by-run samplers are here:
//! `Random`/`Tpe` plus `Qmc`/`Dehb`/`Nsga2`/`CmaEs` each a
//! factory returning the same handle type.
//!
//! **`Grid` is deliberately deferred**: every
//! factory here is built with no search space, because the Python model is
//! define-by-run — the space is discovered as the objective calls `suggest_*`.
//! `Grid::new` alone needs the whole [`SpaceSchema`](atune_facade::space) up
//! front (like Optuna's `GridSampler(search_space)`), so it needs an explicit
//! `Grid(search_space=...)` argument whose values must also match what the
//! objective suggests. That is a small, separable follow-up, not a rushed
//! addition to a headline release.
//!
//! Every core sampler is **seedless**: determinism is the *study* seed (see
//! [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)),
//! from which each per-trial sampler
//! seed is derived, so none of these factories takes a `seed` argument — the one
//! `create_study(seed=...)` carries is the whole reproducibility story. `Random`
//! and `Tpe` keep a familiarity `seed=None` that is recorded-then-ignored; the
//! factories simply omit it (they have no per-sampler knob it could mean.

use std::sync::Arc;

use pyo3::prelude::*;

use crate::errors::err_to_py;

/// An opaque, immutable handle to a configured core sampler.
///
/// Produced by the `atune.samplers` factories and consumed by
/// [`create_study`](crate::create_study). It carries an
/// `Arc<dyn Sampler>`, which is `Send + Sync`, so the handle is freely shared.
#[pyclass(name = "Sampler", frozen, module = "atune.samplers")]
pub(crate) struct Sampler {
    inner: Arc<dyn atune_facade::sampler::Sampler>,
}

impl Sampler {
    /// The wrapped core sampler, cloned (an `Arc` bump).
    pub(crate) fn inner(&self) -> Arc<dyn atune_facade::sampler::Sampler> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl Sampler {
    /// A short, stable repr naming the handle.
    #[allow(clippy::unused_self, reason = "pyo3 requires `&self` on a `__repr__`")]
    fn __repr__(&self) -> &'static str {
        "<atune.samplers.Sampler>"
    }
}

/// The uniform-random sampler (`atune.samplers.Random`).
///
/// `seed` is accepted for Optuna familiarity but is **not** the reproducibility
/// knob: determinism is governed by the *study* seed passed to
/// `create_study(seed=...)`, from which every per-trial sampler seed is derived.
/// (see [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
/// It is recorded here so the
/// argument is not silently dropped, and ignored by the stateless core sampler.
#[pyfunction]
#[pyo3(name = "Random", signature = (*, seed=None))]
#[allow(
    unused_variables,
    reason = "seed is Optuna-familiar API; study seed governs determinism"
)]
pub(crate) fn random(seed: Option<u64>) -> Sampler {
    Sampler {
        inner: Arc::new(atune_facade::Random::new()),
    }
}

/// The Tree-structured Parzen Estimator sampler (`atune.samplers.Tpe`).
///
/// The knobs map one-for-one onto the core `Tpe` builder; the defaults match
/// Optuna's. `seed` is accepted for familiarity and ignored for the same reason
/// as [`random`]'s: TPE here is seeded per trial number from the study seed, so
/// it is single-worker deterministic and replayable (the
/// history-dependent-sampler clause).
#[pyfunction]
#[pyo3(
    name = "Tpe",
    signature = (
        *,
        seed=None,
        n_startup_trials=10,
        n_ei_candidates=24,
        gamma=0.25,
        prior_weight=1.0,
        constant_liar=true,
    )
)]
#[allow(
    unused_variables,
    clippy::needless_pass_by_value,
    reason = "seed is Optuna-familiar API; study seed governs determinism"
)]
pub(crate) fn tpe(
    seed: Option<u64>,
    n_startup_trials: usize,
    n_ei_candidates: usize,
    gamma: f64,
    prior_weight: f64,
    constant_liar: bool,
) -> Sampler {
    let sampler = atune_facade::Tpe::new()
        .with_startup_trials(n_startup_trials)
        .with_ei_candidates(n_ei_candidates)
        .with_gamma(gamma)
        .with_prior_weight(prior_weight)
        .with_constant_liar(constant_liar);
    Sampler {
        inner: Arc::new(sampler),
    }
}

/// The scrambled-Sobol quasi-random sampler (`atune.samplers.Qmc`).
///
/// A low-discrepancy sequence that fills the space more evenly than uniform
/// `Random`. Seedless: the point index is derived from the trial number, so the
/// sequence is a pure function of the study seed (see
/// [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
#[pyfunction]
#[pyo3(name = "Qmc", signature = ())]
pub(crate) fn qmc() -> Sampler {
    Sampler {
        inner: Arc::new(atune_facade::Qmc::new()),
    }
}

/// The differential-evolution-Hyperband sampler (`atune.samplers.Dehb`).
///
/// `min_fidelity`/`max_fidelity` bound the successive-halving ladder (in the
/// study's resource unit) and `eta` is its reduction factor. `mutation_factor`
/// and `crossover_prob` are the DE knobs. Seedless — the DE population's
/// randomness is derived from the study seed. Invalid fidelities/`eta` surface
/// the core error.
#[pyfunction]
#[pyo3(
    name = "Dehb",
    signature = (min_fidelity, max_fidelity, *, eta=3, mutation_factor=0.5, crossover_prob=0.5)
)]
pub(crate) fn dehb(
    min_fidelity: u64,
    max_fidelity: u64,
    eta: u32,
    mutation_factor: f64,
    crossover_prob: f64,
) -> PyResult<Sampler> {
    // `eta == 3` is the default reduction factor, so `new` and `with_eta(.., 3)`
    // are equivalent; the brief prefers `new` for the default path.
    let dehb = if eta == 3 {
        atune_facade::Dehb::new(min_fidelity, max_fidelity)
    } else {
        atune_facade::Dehb::with_eta(min_fidelity, max_fidelity, eta)
    }
    .map_err(err_to_py)?
    .with_mutation_factor(mutation_factor)
    .with_crossover_prob(crossover_prob);
    Ok(Sampler {
        inner: Arc::new(dehb),
    })
}

/// The NSGA-II multi-objective sampler (`atune.samplers.Nsga2`).
///
/// `population_size` sets the generation size; `crossover_eta`/`mutation_eta`
/// are the SBX / polynomial-mutation distribution indices, `swapping_prob` the
/// categorical uniform-crossover swap probability, and `mutation_rate` the
/// per-gene mutation probability — `None` keeps the customary `1/d`. Seedless.
/// An out-of-range population size surfaces the core error.
#[pyfunction]
#[pyo3(
    name = "Nsga2",
    signature = (
        *,
        population_size=50,
        crossover_eta=20.0,
        mutation_eta=20.0,
        swapping_prob=0.5,
        mutation_rate=None,
    )
)]
pub(crate) fn nsga2(
    population_size: usize,
    crossover_eta: f64,
    mutation_eta: f64,
    swapping_prob: f64,
    mutation_rate: Option<f64>,
) -> PyResult<Sampler> {
    let mut nsga2 = atune_facade::Nsga2::with_population_size(population_size)
        .map_err(err_to_py)?
        .with_crossover_eta(crossover_eta)
        .with_mutation_eta(mutation_eta)
        .with_swapping_prob(swapping_prob);
    // `None` leaves the customary 1/d rate untouched.
    if let Some(rate) = mutation_rate {
        nsga2 = nsga2.with_mutation_rate(rate);
    }
    Ok(Sampler {
        inner: Arc::new(nsga2),
    })
}

/// The in-house CMA-ES sampler (`atune.samplers.CmaEs`).
///
/// The reference continuous black-box optimizer: it learns the shape of the
/// landscape into a covariance matrix. `initial_sigma` is the initial global
/// step size (in the unit hypercube); `population_size` overrides the default
/// `4 + ⌊3 ln d⌋` offspring per generation when given. Seedless — its draws come
/// from the trial's derived seed.
#[pyfunction]
#[pyo3(name = "CmaEs", signature = (*, initial_sigma=0.2, population_size=None))]
pub(crate) fn cmaes(initial_sigma: f64, population_size: Option<usize>) -> Sampler {
    let mut cmaes = atune_facade::cmaes::Cmaes::new().with_initial_sigma(initial_sigma);
    if let Some(lambda) = population_size {
        cmaes = cmaes.with_population_size(lambda);
    }
    Sampler {
        inner: Arc::new(cmaes),
    }
}
