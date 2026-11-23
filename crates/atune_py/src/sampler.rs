//! The opaque sampler handle and its `atune.samplers` factories.
//!
//! `create_study(sampler=...)` takes an opaque [`Sampler`] handle. All factories
//! return the same handle type. Population and GP samplers need a declared
//! `create_study(search_space=...)` to propose jointly; without it, they use
//! their core independent fallback. `Random`, `Tpe`, and `Qmc` also support
//! spaces discovered through `suggest_*` calls.
//!
//! [`Grid`](grid) accepts its space directly because
//! [`Grid::try_new`](atune_facade::Grid) needs the whole space up front to enumerate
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

use pyo3::prelude;
use pyo3::prelude::{Bound, PyAnyMethods, PyDictMethods, PyResult, pyfunction, pymethods};
use pyo3::types::{PyAny, PyDict};

use crate::errors::{self, AtuneError};
use crate::frozen::FrozenTrial;
use crate::{convert, history};
use atune_facade::auto_sampler::AutoSamplerSettings;
use atune_facade::carbs::Carbs;
use atune_facade::cmaes::Cmaes;
use atune_facade::gp::GpEi;
use atune_facade::sampler::QmcSequence;
use atune_facade::space::{CatChoices, Distribution, ParamSpec, SpacePolicy, SpaceSchema};
use atune_facade::study::{Direction, StudyConfig};
use atune_facade::{auto_sampler, sampler};

/// An opaque, immutable handle to a configured core sampler.
///
/// Produced by the `atune.samplers` factories and consumed by
/// [`create_study`](crate::create_study). It carries an
/// `Arc<dyn Sampler>`, which is `Send + Sync`, so the handle is freely shared.
#[prelude::pyclass(name = "Sampler", frozen, module = "atune.samplers")]
pub(crate) struct Sampler {
    inner: Arc<dyn sampler::Sampler>,
    declared_space: Option<SpaceSchema>,
    directions: Option<Vec<Direction>>,
}

impl Sampler {
    /// The wrapped core sampler, cloned (an `Arc` bump).
    pub(crate) fn inner(&self) -> Arc<dyn sampler::Sampler> {
        Arc::clone(&self.inner)
    }

    /// Explicit Auto inputs belong to the study, not only to selection.
    pub(crate) fn declared_space(&self) -> Option<&SpaceSchema> {
        self.declared_space.as_ref()
    }

    /// Refuses a create/load that would silently contradict Auto's inputs.
    pub(crate) fn validate_config(&self, config: &StudyConfig) -> PyResult<()> {
        if self
            .directions
            .as_ref()
            .is_some_and(|directions| directions != config.directions())
        {
            return Err(AtuneError::new_err(
                "Auto directions must match the study directions",
            ));
        }
        if self
            .declared_space
            .as_ref()
            .is_some_and(|space| Some(space) != config.space())
        {
            return Err(AtuneError::new_err(
                "Auto search_space must match the stored study search_space",
            ));
        }
        Ok(())
    }
}

#[pymethods]
impl Sampler {
    /// A short, stable repr naming the handle.
    #[expect(clippy::unused_self, reason = "pyo3 requires `&self` on a `__repr__`")]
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
        declared_space: None,
        directions: None,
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
/// `GridSampler(search_space)` takes it — a grid cannot be enumerated before its
/// space is known. There is no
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
        specs.push(grid_param_spec(&key, &value)?);
    }
    let space = SpaceSchema::try_new(specs).map_err(errors::err_to_py)?;
    Ok(Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(atune_facade::Grid::try_new(space).map_err(errors::err_to_py)?),
    })
}

fn grid_param_spec(key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<ParamSpec> {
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
    let typed: Vec<_> = choices
        .map(|choice| convert::categorical_choice(&choice?))
        .collect::<PyResult<_>>()?;
    if typed.is_empty() {
        return Err(AtuneError::new_err(format!(
            "Grid search space entry `{name}` has no choices to enumerate"
        )));
    }
    let choices = CatChoices::try_new_with_typed_choices(typed).map_err(errors::err_to_py)?;
    let dist = Distribution::new_with_categorical_choices(choices);
    ParamSpec::try_new(name, dist).map_err(errors::err_to_py)
}

/// The Tree-structured Parzen Estimator sampler (`atune.samplers.Tpe`).
///
/// The knobs map one-for-one onto the core `Tpe` builder and share its
/// defaults. `seed` raises for the same reason as [`random`]'s: TPE here is
/// seeded per trial number from the study seed, so it is single-worker
/// deterministic and replayable (the history-dependent-sampler clause) and a
/// per-sampler seed could only contradict that.
/// `constraints=True` opts into feasibility-first splits using the canonical
/// values recorded by `Trial.set_constraint`; default False ignores them.
/// `hssp=True` opts into Optuna 5's multi-objective split with hypervolume
/// subset selection; default False samples multi-objective studies uniformly.
/// `multivariate`, `discrete_kernels`, `log_scoring`, `linear_split`,
/// `optuna_bandwidth` and `sharpening` default to True (one joint mixture of
/// product kernels, grid-mass and Aitchison–Aitken kernels, log-space scoring,
/// the `TPESampler` default split `min(ceil(0.1·n), 25)`, which ignores
/// `gamma`, Optuna's per-estimator numeric bandwidths, and, with
/// `multivariate`, candidates and scoring from dimension-aware sharpened
/// kernels). They became defaults together; passing False for all six
/// reproduces the earlier default's seeded trajectory, and False for one
/// turns that ingredient back to its earlier behavior.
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
        constraints=false,
        multivariate=true,
        discrete_kernels=true,
        log_scoring=true,
        hssp=false,
        linear_split=true,
        optuna_bandwidth=true,
        sharpening=true,
    )
)]
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "one keyword per Optuna-familiar TPE knob; a Python signature, not a Rust API"
)]
pub(crate) fn tpe(
    seed: Option<u64>,
    n_startup_trials: usize,
    n_ei_candidates: usize,
    gamma: f64,
    prior_weight: f64,
    constant_liar: bool,
    constraints: bool,
    multivariate: bool,
    discrete_kernels: bool,
    log_scoring: bool,
    hssp: bool,
    linear_split: bool,
    optuna_bandwidth: bool,
    sharpening: bool,
) -> PyResult<Sampler> {
    reject_sampler_seed("Tpe", seed)?;
    let sampler = atune_facade::Tpe::new()
        .with_startup_trials(n_startup_trials)
        .with_ei_candidates(n_ei_candidates)
        .with_gamma(gamma)
        .with_prior_weight(prior_weight)
        .with_constant_liar(constant_liar)
        .with_constraints(constraints)
        .with_multivariate(multivariate)
        .with_discrete_kernels(discrete_kernels)
        .with_log_scoring(log_scoring)
        .with_hssp(hssp)
        .with_linear_split(linear_split)
        .with_optuna_bandwidth(optuna_bandwidth)
        .with_sharpening(sharpening);
    Ok(Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(sampler),
    })
}

/// The quasi-random sampler (`atune.samplers.Qmc`).
///
/// A low-discrepancy sequence that fills the space more evenly than uniform
/// `Random`. The point index is derived from the trial number, so the sequence
/// is a pure function of the study seed (see
/// [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
/// `qmc_type` is `"sobol"` (the default) or `"halton"`; the default sequence is
/// unscrambled. `scramble=True` randomizes it (a linear matrix scramble plus a
/// digital shift for Sobol, digit permutations for Halton) and needs `seed`,
/// because a sampler does not see the study seed; `seed` without `scramble`
/// raises rather than being ignored. The keywords are Optuna's `QMCSampler`
/// spellings. `schema_order=True`, the default, maps sequence dimensions in
/// the declared search-space order, as Optuna and `SciPy` do;
/// `schema_order=False` restores the earlier default, sorted-name order, and
/// its seeded points.
#[pyfunction]
#[pyo3(name = "Qmc", signature = (*, qmc_type="sobol", scramble=false, seed=None, schema_order=true))]
pub(crate) fn qmc(
    qmc_type: &str,
    scramble: bool,
    seed: Option<u64>,
    schema_order: bool,
) -> PyResult<Sampler> {
    let sequence = match qmc_type {
        "sobol" => QmcSequence::Sobol,
        "halton" => QmcSequence::Halton,
        other => {
            return Err(AtuneError::new_err(format!(
                "Qmc: qmc_type must be \"sobol\" or \"halton\", got {other:?}"
            )));
        }
    };
    let mut sampler = atune_facade::Qmc::new()
        .with_sequence(sequence)
        .with_schema_order(schema_order);
    match (scramble, seed) {
        (true, Some(seed)) => sampler = sampler.with_scramble(seed),
        (true, None) => {
            return Err(AtuneError::new_err(
                "Qmc: scramble=True needs seed=; atune samplers do not see the study seed, \
                 so a scrambled sequence is seeded explicitly",
            ));
        }
        (false, Some(_)) => {
            return Err(AtuneError::new_err(
                "Qmc: seed= only seeds the scramble; pass scramble=True or drop seed",
            ));
        }
        (false, None) => {}
    }
    Ok(Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(sampler),
    })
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
    // `eta == 3` is the default reduction factor, so `try_new` and `try_new_with_eta(.., 3)`
    // are equivalent; the brief prefers `new` for the default path.
    let dehb = if eta == 3 {
        atune_facade::Dehb::try_new(min_fidelity, max_fidelity)
    } else {
        atune_facade::Dehb::try_new_with_eta(min_fidelity, max_fidelity, eta)
    }
    .map_err(errors::err_to_py)?
    .with_mutation_factor(mutation_factor)
    .with_crossover_prob(crossover_prob);
    Ok(Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(dehb),
    })
}

/// The NSGA-II multi-objective sampler (`atune.samplers.Nsga2`).
///
/// `population_size` sets the generation size; `crossover_eta`/`mutation_eta`
/// are the SBX / polynomial-mutation distribution indices, `swapping_prob` the
/// categorical uniform-crossover swap probability, and `mutation_prob` the
/// per-gene mutation probability — `None` keeps the customary `1/d`. Seedless.
/// An out-of-range population size surfaces the core error. Recorded canonical
/// constraints are always used for feasibility-first survival.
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
    let mut nsga2 = atune_facade::Nsga2::try_new_with_population_size(population_size)
        .map_err(errors::err_to_py)?
        .with_crossover_eta(crossover_eta)
        .with_mutation_eta(mutation_eta)
        .with_swapping_prob(swapping_prob);
    // `None` leaves the customary 1/d rate untouched.
    if let Some(rate) = mutation_prob {
        nsga2 = nsga2.with_mutation_rate(rate);
    }
    Ok(Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(nsga2),
    })
}

/// The NSGA-III many-objective sampler (`atune.samplers.Nsga3`).
///
/// NSGA-II's variation and feasibility-first ranking with Deb and Jain's
/// reference-point niching in place of crowding distance. `dividing_parameter`
/// sets the Das–Dennis lattice (Optuna's default 3); `reference_points`
/// replaces it with explicit points, one coordinate per objective. The other
/// keywords are [`nsga2`]'s. Seedless; an invalid size, lattice or point set
/// surfaces the core error.
#[pyfunction]
#[pyo3(
    name = "Nsga3",
    signature = (
        *,
        population_size=50,
        dividing_parameter=3,
        reference_points=None,
        crossover_eta=20.0,
        mutation_eta=20.0,
        swapping_prob=0.5,
        mutation_prob=None,
    )
)]
pub(crate) fn nsga3(
    population_size: usize,
    dividing_parameter: usize,
    reference_points: Option<Vec<Vec<f64>>>,
    crossover_eta: f64,
    mutation_eta: f64,
    swapping_prob: f64,
    mutation_prob: Option<f64>,
) -> PyResult<Sampler> {
    let mut nsga3 = atune_facade::Nsga3::try_new_with_population_size(population_size)
        .map_err(errors::err_to_py)?
        .with_dividing_parameter(dividing_parameter)
        .map_err(errors::err_to_py)?
        .with_crossover_eta(crossover_eta)
        .with_mutation_eta(mutation_eta)
        .with_swapping_prob(swapping_prob);
    if let Some(points) = reference_points {
        nsga3 = nsga3
            .with_reference_points(points)
            .map_err(errors::err_to_py)?;
    }
    if let Some(rate) = mutation_prob {
        nsga3 = nsga3.with_mutation_rate(rate);
    }
    Ok(Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(nsga3),
    })
}

/// The in-house CMA-ES sampler (`atune.samplers.CmaEs`).
///
/// The reference continuous black-box optimizer: it learns the shape of the
/// landscape into a covariance matrix. `sigma0` is the initial global
/// step size (in the unit hypercube); when omitted it is 1/6, or 0.2 with
/// `optuna_init=False`. `popsize` overrides the default
/// `4 + ⌊3 ln d⌋` offspring per generation when given. Seedless — its draws come
/// from the trial's derived seed. It models only a declared space: pass
/// `create_study(search_space=...)`, or every parameter is drawn independently.
///
/// `sigma0`, `popsize`, `use_separable_cma` and `with_margin` are spelled as
/// Optuna's `CmaEsSampler` spells them; the Rust builder's own names are
/// `with_initial_sigma`/`with_population_size`/`with_separable`/`with_margin`.
/// `optuna_init=True`, the default, enables one independent startup trial,
/// Optuna's unit-box sigma default, and `SepCMA` resampling when
/// `use_separable_cma=True`; an explicit `sigma0` still overrides the Optuna
/// default. `optuna_init=False` restores the earlier default's seeded
/// trajectory, and is the only setting that restores its saved state.
/// `active=True` adds the negative-weight (active) covariance update, which
/// Optuna has no keyword for. `active`, `use_separable_cma` and `with_margin`
/// default to False; combining `with_margin` with
/// `use_separable_cma` raises, as in Optuna. `source_trials` (Optuna's keyword)
/// warm-starts the initial mean, step size and covariance from an earlier
/// study's trials, typically `other_study.trials` (WS-CMA-ES,
/// `Cmaes::with_warm_start`): only completed single-objective trials whose
/// parameter set equals this study's space are used. It raises with
/// `use_separable_cma`, as in Optuna, and when no source trial is completed
/// with one finite value; too few matching sources raise at the first sample.
#[pyfunction]
#[pyo3(
    name = "CmaEs",
    signature = (*, sigma0=None, popsize=None, use_separable_cma=false, with_margin=false, active=false, optuna_init=true, source_trials=None)
)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "these independent booleans mirror the established Python sampler keyword API"
)]
pub(crate) fn cmaes(
    sigma0: Option<f64>,
    popsize: Option<usize>,
    use_separable_cma: bool,
    with_margin: bool,
    active: bool,
    optuna_init: bool,
    source_trials: Option<Vec<Bound<'_, FrozenTrial>>>,
) -> PyResult<Sampler> {
    let mut cmaes = Cmaes::new()
        .with_active(active)
        .with_separable(use_separable_cma)
        .map_err(errors::err_to_py)?
        .with_margin(with_margin)
        .map_err(errors::err_to_py)?
        .with_optuna_init(optuna_init);
    if let Some(sigma0) = sigma0 {
        cmaes = cmaes.with_initial_sigma(sigma0);
    }
    if let Some(lambda) = popsize {
        cmaes = cmaes.with_population_size(lambda);
    }
    if let Some(trials) = source_trials {
        cmaes = cmaes
            .with_warm_start(trials.iter().map(|trial| trial.get().inner.clone()))
            .map_err(errors::err_to_py)?;
    }
    Ok(Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(cmaes),
    })
}

/// Gaussian-process log expected improvement (`atune.samplers.GpEi`).
///
/// Seedless; randomness comes from the study seed. It is not Optuna's
/// `GPSampler` implementation. Declare `create_study(search_space=...)` to
/// activate its joint model. `optuna_search=True`, the default, runs ten
/// independent startup trials followed by 2048 Sobol candidates and up to ten
/// bounded L-BFGS starts (combine with `ard=True` for an ARD model with this
/// search). `optuna_search=False` restores the earlier default's search and
/// seeded trajectory: a QMC warmup whose floor is `n_startup_trials` (at
/// least two, as Optuna's `GPSampler` keyword is; `None` keeps Rust's
/// dimension-dependent floor), then `n_candidates` random acquisition
/// candidates polished by `refinement_rounds`. Those three keywords are read
/// only with `optuna_search=False`; the default search's schedule is fixed.
/// Five model settings, each False by default: `ard` (one lengthscale per
/// axis, fitted under Optuna's prior), `mixed_space` (a Hamming kernel for
/// categoricals and a discrete search), `constraints` (log EI plus the log
/// probability that the values recorded by `Trial.set_constraint` are
/// feasible), `pending_points` (condition on running trials at the posterior
/// mean, the kriging believer, rather than Optuna's Monte Carlo fantasies),
/// and `multi_objective` (log expected hypervolume improvement over every
/// objective).
#[pyfunction]
#[pyo3(
    name = "GpEi",
    signature = (
        *,
        n_startup_trials=None,
        n_candidates=512,
        refinement_rounds=8,
        ard=false,
        mixed_space=false,
        constraints=false,
        pending_points=false,
        multi_objective=false,
        optuna_search=true,
    )
)]
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "one keyword per opt-in GP setting; a Python signature, not a Rust API"
)]
pub(crate) fn gp_ei(
    n_startup_trials: Option<usize>,
    n_candidates: usize,
    refinement_rounds: usize,
    ard: bool,
    mixed_space: bool,
    constraints: bool,
    pending_points: bool,
    multi_objective: bool,
    optuna_search: bool,
) -> Sampler {
    let mut sampler = GpEi::new()
        .with_candidates(n_candidates)
        .with_refinement_rounds(refinement_rounds)
        .with_ard(ard)
        .with_mixed_space(mixed_space)
        .with_constraints(constraints)
        .with_pending_points(pending_points)
        .with_multi_objective(multi_objective)
        .with_optuna_search(optuna_search);
    if let Some(warmup) = n_startup_trials {
        sampler = sampler.with_warmup(warmup);
    }
    Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(sampler),
    }
}

/// Cost-aware regional Bayesian search (`atune.samplers.Carbs`).
///
/// Requires exactly two objectives: performance and a strictly positive,
/// explicitly returned cost with minimize direction. `cost_objective` names
/// the cost index (default 1); no elapsed-clock cost is inferred. Seedless.
/// `n_startup_trials=None` keeps Rust's dimension-dependent QMC warmup floor.
/// Declare `create_study(search_space=...)` to activate regional GP search.
#[pyfunction]
#[pyo3(name = "Carbs", signature = (*, n_startup_trials=None, n_candidates=24, search_radius=0.25, cost_objective=1))]
pub(crate) fn carbs(
    n_startup_trials: Option<usize>,
    n_candidates: usize,
    search_radius: f64,
    cost_objective: usize,
) -> PyResult<Sampler> {
    if !search_radius.is_finite() || search_radius <= 0.0 || cost_objective > 1 {
        return Err(AtuneError::new_err(
            "Carbs requires a positive finite search_radius and cost_objective 0 or 1",
        ));
    }
    let mut sampler = Carbs::new()
        .with_candidates(n_candidates)
        .with_search_radius(search_radius)
        .with_cost_objective(cost_objective);
    if let Some(warmup) = n_startup_trials {
        sampler = sampler.with_warmup(warmup);
    }
    Ok(Sampler {
        declared_space: None,
        directions: None,
        inner: Arc::new(sampler),
    })
}

/// Selects one sampler from explicit space, budget, and directions.
///
/// `search_space` uses atune's distribution description dicts, exactly the
/// shape `FrozenTrial.distributions` returns. Selection calls the facade's
/// static rule ladder once; it does not learn, and it switches during
/// `optimize` only under `gp_cost_budget`. Pass matching distributions and
/// directions to the study/objective.
/// The factory is seedless; determinism comes from `create_study(seed=...)`.
///
/// `gp_cost_budget` (opt-in, `None` by default) bounds GP-EI's per-ask cost
/// when the ladder picks GP-EI: it serves asks while the estimate
/// `n³ + n²·d` (n completed trials, capped at GP-EI's training cap, d the
/// dimension) fits the budget, then TPE serves every later ask. The switch
/// reads no clock and happens at most once. The Rust default calibration,
/// `DEFAULT_GP_COST_BUDGET`, is `17_301_504` (the cost at 256 trials in 8
/// dimensions). Other picks ignore it.
#[pyfunction]
#[pyo3(
    name = "Auto",
    signature = (search_space, *, n_trials=None, directions=None, gp_cost_budget=None)
)]
pub(crate) fn auto(
    search_space: &Bound<'_, PyDict>,
    n_trials: Option<u64>,
    directions: Option<Vec<String>>,
    gp_cost_budget: Option<u64>,
) -> PyResult<Sampler> {
    let space = history::space_from_py(search_space)?;
    let directions: Vec<_> = directions
        .unwrap_or_else(|| vec!["minimize".to_owned()])
        .iter()
        .map(|direction| convert::direction_from_str(direction))
        .collect::<PyResult<_>>()?;
    if directions.is_empty() {
        return Err(AtuneError::new_err("directions must not be empty"));
    }
    let budget = n_trials.map_or_else(
        atune_facade::Budget::new,
        atune_facade::Budget::new_with_trials,
    );
    let mut settings = AutoSamplerSettings::new();
    if let Some(cost_budget) = gp_cost_budget {
        settings = settings.with_gp_cost_budget(cost_budget);
    }
    Ok(Sampler {
        inner: auto_sampler::auto_sampler_with(
            &space,
            &budget,
            &directions,
            &SpacePolicy::new(),
            &settings,
        )
        .map_err(errors::err_to_py)?,
        declared_space: Some(space),
        directions: Some(directions),
    })
}
