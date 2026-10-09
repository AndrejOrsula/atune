//! The opaque sampler handle and its `atune.samplers` factories.
//!
//! `create_study(sampler=...)` takes an opaque [`Sampler`] handle. The
//! define-by-run samplers are here:
//! `Random`/`Tpe` plus `Qmc`/`Dehb`/`Nsga2`/`CmaEs`, each a factory returning
//! the same handle type.
//!
//! [`Grid`](grid) is the one exception to define-by-run, because
//! [`Grid::new`](atune_facade::Grid) needs the whole space up front to enumerate
//! it — so, exactly as Optuna's `GridSampler(search_space)` does, it takes the
//! space as an argument instead of discovering it.
//!
//! Every core sampler is **seedless**: determinism is the *study* seed (see
//! [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)),
//! from which each per-trial sampler
//! seed is derived, so none of these factories has a seed of its own — the one
//! `create_study(seed=...)` carries is the whole reproducibility story.
//!
//! `Random` and `Tpe` keep the Optuna-familiar `seed=None` keyword in their
//! signatures **only so that passing it can be answered**: a non-`None` value
//! [raises](reject_sampler_seed) and says where determinism actually lives.
//! `TPESampler(seed=7)` is a line thousands of Optuna scripts contain, and
//! accepting it while ignoring it made every one of those scripts quietly mean
//! something else here. The `Qmc`/`Dehb`/`Nsga2`/`CmaEs` factories omit the
//! keyword entirely (they have no per-sampler knob it could mean).

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::{AtuneError, err_to_py};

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

/// Rejects a per-sampler `seed=`, naming the knob that does govern determinism.
///
/// The keyword exists in the signature so that a migrating user who writes it
/// gets this message rather than a `TypeError` about an unexpected argument —
/// and gets it *instead of* a silently ignored value, which is the same class of
/// defect as a semantic difference: the script runs and means something else.
///
/// # Errors
///
/// [`AtuneError`] whenever `seed` is not `None`.
fn reject_sampler_seed(factory: &str, seed: Option<u64>) -> PyResult<()> {
    if seed.is_none() {
        return Ok(());
    }
    Err(AtuneError::new_err(format!(
        "{factory}(seed=...) is not the reproducibility knob: pass \
         create_study(seed=...) instead — every per-trial sampler seed is derived from it"
    )))
}

/// The uniform-random sampler (`atune.samplers.Random`).
///
/// `seed` is **not** the reproducibility knob and passing it raises: determinism
/// is governed by the *study* seed passed to `create_study(seed=...)`, from which
/// every per-trial sampler seed is derived (see
/// [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
/// The keyword is kept in the signature purely so that mistake can be answered
/// with that sentence instead of being ignored.
#[pyfunction]
#[pyo3(name = "Random", signature = (*, seed=None))]
pub(crate) fn random(seed: Option<u64>) -> PyResult<Sampler> {
    reject_sampler_seed("Random", seed)?;
    Ok(Sampler {
        inner: Arc::new(atune_facade::Random::new()),
    })
}

/// The exhaustive grid sampler (`atune.samplers.Grid`).
///
/// Walks every point of a finite space, once each, in a fixed order: trial `n`
/// gets grid point `n`, with the **last-declared parameter varying fastest**. It
/// is stateless (the point is computed from the trial number, so 16 workers cover
/// the grid exactly once and a resumed study picks up where the numbering left
/// off), and it **ends**: once every point has been handed out `optimize` returns
/// normally instead of raising, so `n_trials` larger than the grid — or no
/// `n_trials` at all — runs the grid and stops.
///
/// **Expect one trailing `failed` trial**, whose error is `search space
/// exhausted`. The ask that discovers the end has already created its trial record
/// durably (creation and the lifecycle reservation are one atomic step), so the
/// record cannot be withdrawn and is finished `failed` with the reason recorded. It
/// carries no parameters and no value, no sampler ever sees it, and `best_trial`
/// and `best_value` ignore it — but `study.trials` lists it, `get_trials(states=…)`
/// returns it, and it counts against `max_trials`. A four-point grid therefore
/// leaves five records, four of them `complete`.
///
/// `search_space` is a dict of `name -> choices`, as Optuna's
/// `GridSampler(search_space)` takes it — this is the one sampler here that needs
/// a space, because a grid cannot be enumerated before it is known. There is no
/// `seed`: the order is fixed, not random.
///
/// **Each axis is a categorical over the values given, so the objective must
/// suggest that parameter with `suggest_categorical(name, choices)` and the same
/// choices in the same order.** One rule rather than an inference from the
/// values' Python types: a `[16, 32, 64]` axis guessed into an integer range
/// would silently stop matching a `suggest_categorical`, and a `[1, 2, 3]` axis
/// guessed the other way would silently stop matching a `suggest_int` — the grid
/// would then be quietly ignored for that parameter, which is the one outcome
/// worth engineering against. As a categorical it either matches the objective's
/// own distribution or raises. The numbers survive the round trip: a categorical
/// over numeric choices reads back out of
/// [`params`](crate::frozen::FrozenTrial) as `int`/`float`, under the rule
/// [`categorical_value`](crate::convert::categorical_value) documents.
///
/// A continuous parameter cannot be gridded and an empty choice list is
/// rejected, both as the core's own error; so is a space whose point count
/// exceeds the core's `MAX_GRID_POINTS` ceiling.
#[pyfunction]
#[pyo3(name = "Grid", signature = (search_space))]
pub(crate) fn grid(search_space: &Bound<'_, PyDict>) -> PyResult<Sampler> {
    let mut specs = Vec::with_capacity(search_space.len());
    // A Python dict preserves insertion order, so the declaration order — which
    // is what decides *which* parameter varies fastest — is the order the caller
    // wrote the space in.
    for (key, value) in search_space {
        let name = key.extract::<String>().map_err(|_| {
            AtuneError::new_err(
                "a Grid search space is keyed by parameter name, so every key \
                                 must be a string",
            )
        })?;
        let choices = value.try_iter().map_err(|_| {
            AtuneError::new_err(format!(
                "Grid search space entry `{name}` must be a sequence of choices"
            ))
        })?;
        let typed = choices
            .map(|choice| crate::convert::categorical_choice(&choice?))
            .collect::<PyResult<Vec<_>>>()?;
        if typed.is_empty() {
            return Err(AtuneError::new_err(format!(
                "Grid search space entry `{name}` has no choices to enumerate"
            )));
        }
        let choices = atune_facade::space::CatChoices::from_typed(typed).map_err(err_to_py)?;
        let dist = atune_facade::space::Distribution::cat(choices);
        specs.push(atune_facade::space::ParamSpec::new(name, dist).map_err(err_to_py)?);
    }
    let space = atune_facade::space::SpaceSchema::new(specs).map_err(err_to_py)?;
    Ok(Sampler {
        inner: Arc::new(atune_facade::Grid::new(space).map_err(err_to_py)?),
    })
}

/// The Tree-structured Parzen Estimator sampler (`atune.samplers.Tpe`).
///
/// The knobs map one-for-one onto the core `Tpe` builder; the defaults match
/// Optuna's. `seed` raises for the same reason as [`random`]'s: TPE here is
/// seeded per trial number from the study seed, so it is single-worker
/// deterministic and replayable (the history-dependent-sampler clause) and a
/// per-sampler seed could only contradict that.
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
pub(crate) fn tpe(
    seed: Option<u64>,
    n_startup_trials: usize,
    n_ei_candidates: usize,
    gamma: f64,
    prior_weight: f64,
    constant_liar: bool,
) -> PyResult<Sampler> {
    reject_sampler_seed("Tpe", seed)?;
    let sampler = atune_facade::Tpe::new()
        .with_startup_trials(n_startup_trials)
        .with_ei_candidates(n_ei_candidates)
        .with_gamma(gamma)
        .with_prior_weight(prior_weight)
        .with_constant_liar(constant_liar);
    Ok(Sampler {
        inner: Arc::new(sampler),
    })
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
/// categorical uniform-crossover swap probability, and `mutation_prob` the
/// per-gene mutation probability — `None` keeps the customary `1/d`. Seedless.
/// An out-of-range population size surfaces the core error.
///
/// `population_size`, `swapping_prob` and `mutation_prob` are spelled as Optuna's
/// `NSGAIISampler` spells them. `crossover_eta` and `mutation_eta` are
/// **not** Optuna's: it configures SBX and polynomial mutation through operator
/// *objects* (`optuna.samplers.nsgaii.SBXCrossover(eta=…)`) rather than sampler
/// keywords, so there is no spelling of theirs to adopt — a different model, not
/// a different name.
#[pyfunction]
#[pyo3(
    name = "Nsga2",
    signature = (
        *,
        population_size=50,
        crossover_eta=20.0,
        mutation_eta=20.0,
        swapping_prob=0.5,
        mutation_prob=None,
    )
)]
pub(crate) fn nsga2(
    population_size: usize,
    // Deliberately not Optuna's spelling: see the note above — Optuna has no
    // keyword for these two, only operator objects.
    crossover_eta: f64,
    mutation_eta: f64,
    swapping_prob: f64,
    mutation_prob: Option<f64>,
) -> PyResult<Sampler> {
    let mut nsga2 = atune_facade::Nsga2::with_population_size(population_size)
        .map_err(err_to_py)?
        .with_crossover_eta(crossover_eta)
        .with_mutation_eta(mutation_eta)
        .with_swapping_prob(swapping_prob);
    // `None` leaves the customary 1/d rate untouched.
    if let Some(rate) = mutation_prob {
        nsga2 = nsga2.with_mutation_rate(rate);
    }
    Ok(Sampler {
        inner: Arc::new(nsga2),
    })
}

/// The in-house CMA-ES sampler (`atune.samplers.CmaEs`).
///
/// The reference continuous black-box optimizer: it learns the shape of the
/// landscape into a covariance matrix. `sigma0` is the initial global
/// step size (in the unit hypercube); `popsize` overrides the default
/// `4 + ⌊3 ln d⌋` offspring per generation when given. Seedless — its draws come
/// from the trial's derived seed.
///
/// Both keywords are spelled as Optuna's `CmaEsSampler` spells them; the
/// Rust builder's own names are `with_initial_sigma`/`with_population_size`,
/// which is the one place the two languages differ on this sampler.
#[pyfunction]
#[pyo3(name = "CmaEs", signature = (*, sigma0=0.2, popsize=None))]
pub(crate) fn cmaes(sigma0: f64, popsize: Option<usize>) -> Sampler {
    let mut cmaes = atune_facade::cmaes::Cmaes::new().with_initial_sigma(sigma0);
    if let Some(lambda) = popsize {
        cmaes = cmaes.with_population_size(lambda);
    }
    Sampler {
        inner: Arc::new(cmaes),
    }
}
