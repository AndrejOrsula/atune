//! The opaque scheduler handle and its `atune.schedulers` factories.
//!
//! Mirrors the [`Sampler`](crate::sampler::Sampler) design: an opaque, immutable
//! handle carrying an `Arc<dyn Scheduler>` that `create_study(scheduler=...)`
//! consumes. A scheduler is the superset of a pruner — the pruners
//! (`Median`/`Percentile`/`Asha`/`Hyperband`/`Wilcoxon`), the `Patient`
//! decorator that wraps another handle, the fork-capable population schedulers
//! `Pbt` and `Pb2`, and the pause-and-resume `FreezeThaw` (see [Samplers and
//! schedulers](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/)).
//!
//! Every built-in scheduler except `FreezeThaw` decides from the ask-time study
//! view and persists no state of its own; `FreezeThaw` persists its partial
//! curves through the study's scheduler-state seam. Either way — like the
//! samplers — determinism is the study seed:
//! single-worker with a fixed seed is reproducible, and under parallelism a
//! scheduled study is *replayable*, not *pre-determined*.
//! (see [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! None of these factories takes a seed.

use std::sync::Arc;

use pyo3::prelude;
use pyo3::prelude::{PyResult, pyfunction, pymethods};

use crate::errors::{self, AtuneError};
use atune_facade::pb2::MAX_CANDIDATES;
use atune_facade::scheduler;
use atune_facade::scheduler::{
    AshaPruner, FreezeThaw, HyperbandPruner, Patient, Pb2, RestartMode, TieBreak, WilcoxonPruner,
};

/// An opaque, immutable handle to a configured core scheduler.
///
/// Produced by the `atune.schedulers` factories and consumed by
/// [`create_study`](crate::create_study). It carries an
/// `Arc<dyn Scheduler>`, which is `Send + Sync`, so the handle is freely shared —
/// and, crucially, so [`Patient`](patient) can wrap another handle.
#[prelude::pyclass(name = "Scheduler", frozen, module = "atune.schedulers")]
pub(crate) struct Scheduler {
    inner: Arc<dyn scheduler::Scheduler>,
}

impl Scheduler {
    /// The wrapped core scheduler, cloned (an `Arc` bump).
    pub(crate) fn inner(&self) -> Arc<dyn scheduler::Scheduler> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl Scheduler {
    /// A short, stable repr naming the handle.
    #[expect(clippy::unused_self, reason = "pyo3 requires `&self` on a `__repr__`")]
    fn __repr__(&self) -> &'static str {
        "<atune.schedulers.Scheduler>"
    }
}

/// Builds a [`MedianPruner`](atune_facade::scheduler::MedianPruner) handle,
/// shared by the `Median` and `Percentile` factories.
///
/// `percentile` is **not** a distinct type: `Some(p)` starts from
/// `MedianPruner::try_new_with_percentile(p)?`, `None` from the plain
/// `MedianPruner::new()`.
/// `variance_aware` is applied with `with_dispersion(Std)` — a *builder* — rather
/// than the `variance_aware()` *constructor*, which would reset the guards this
/// chain just set.
fn build_median(
    percentile: Option<f64>,
    n_startup_trials: usize,
    n_warmup_steps: u64,
    n_min_trials: usize,
    variance_aware: bool,
    kappa: f64,
) -> PyResult<Scheduler> {
    use atune_facade::scheduler::{Dispersion, MedianPruner};

    let mut pruner = match percentile {
        Some(p) => MedianPruner::try_new_with_percentile(p).map_err(errors::err_to_py)?,
        None => MedianPruner::new(),
    }
    .with_startup_trials(n_startup_trials)
    .with_warmup_steps(n_warmup_steps)
    .with_min_trials(n_min_trials)
    .with_kappa(kappa);
    if variance_aware {
        pruner = pruner.with_dispersion(Dispersion::Std);
    }
    Ok(Scheduler {
        inner: Arc::new(pruner),
    })
}

/// Median / percentile stopping (`atune.schedulers.Median`).
///
/// Prunes a trial worse than the `percentile`-th percentile (default the median)
/// of the completed trials at the same step. `n_startup_trials`/`n_warmup_steps`/
/// `n_min_trials` are the warm-up guards; `variance_aware=True` prunes only past
/// `kappa` standard deviations of the competitors' spread, for noisy RL curves.
///
/// The three guards are spelled as Optuna's `MedianPruner` spells them;
/// `variance_aware` and `kappa` are atune's own, and Optuna has no counterpart
/// to them.
#[pyfunction]
#[pyo3(
    name = "Median",
    signature = (
        *,
        percentile=None,
        n_startup_trials=5,
        n_warmup_steps=0,
        n_min_trials=1,
        variance_aware=false,
        kappa=1.0,
    )
)]
pub(crate) fn median(
    percentile: Option<f64>,
    n_startup_trials: usize,
    n_warmup_steps: u64,
    n_min_trials: usize,
    variance_aware: bool,
    kappa: f64,
) -> PyResult<Scheduler> {
    build_median(
        percentile,
        n_startup_trials,
        n_warmup_steps,
        n_min_trials,
        variance_aware,
        kappa,
    )
}

/// Percentile stopping (`atune.schedulers.Percentile`).
///
/// The same path as [`Median`](median) with the percentile named explicitly, for
/// familiarity. A `percentile` outside `(0, 100)` surfaces the core error. The
/// guards carry Optuna's `PercentilePruner` spellings, exactly as
/// [`Median`](median)'s do.
#[pyfunction]
#[pyo3(
    name = "Percentile",
    signature = (
        percentile,
        *,
        n_startup_trials=5,
        n_warmup_steps=0,
        n_min_trials=1,
        variance_aware=false,
        kappa=1.0,
    )
)]
pub(crate) fn percentile(
    percentile: f64,
    n_startup_trials: usize,
    n_warmup_steps: u64,
    n_min_trials: usize,
    variance_aware: bool,
    kappa: f64,
) -> PyResult<Scheduler> {
    build_median(
        Some(percentile),
        n_startup_trials,
        n_warmup_steps,
        n_min_trials,
        variance_aware,
        kappa,
    )
}

/// Asynchronous Successive Halving (`atune.schedulers.Asha`).
///
/// Prunes a trial not in the top `1/reduction_factor` of those that reached its
/// rung, over a ladder from `min_resource` to `max_resource`. Malformed rungs
/// surface the core error.
///
/// **Two differences from Optuna's `SuccessiveHalvingPruner`, both deliberate.**
/// Optuna defaults `min_resource="auto"` and derives `max_resource` from the
/// first completed trial; atune requires **both bounds, positionally**, because
/// an inferred ladder makes the same study prune differently depending on which
/// trial happened to finish first — the resource range is a property of the
/// objective, and the objective's author knows it. And atune's
/// `reduction_factor` defaults to **3** where Optuna's defaults to 4; the value
/// is kept because changing it would silently change how aggressively every
/// existing ASHA study prunes. Pass `reduction_factor=4` for Optuna's ladder.
#[pyfunction]
#[pyo3(name = "Asha", signature = (min_resource, max_resource, *, reduction_factor=3))]
pub(crate) fn asha(
    min_resource: u64,
    max_resource: u64,
    reduction_factor: u32,
) -> PyResult<Scheduler> {
    let pruner = AshaPruner::try_new(min_resource, max_resource, reduction_factor)
        .map_err(errors::err_to_py)?;
    Ok(Scheduler {
        inner: Arc::new(pruner),
    })
}

/// Hyperband (`atune.schedulers.Hyperband`).
///
/// ASHA within a `crc32(study, trial)`-assigned bracket, hedging the
/// aggressiveness of the halving over the same `min_resource`/`max_resource`
/// ladder.
#[pyfunction]
#[pyo3(name = "Hyperband", signature = (min_resource, max_resource, *, reduction_factor=3))]
pub(crate) fn hyperband(
    min_resource: u64,
    max_resource: u64,
    reduction_factor: u32,
) -> PyResult<Scheduler> {
    let pruner = HyperbandPruner::try_new(min_resource, max_resource, reduction_factor)
        .map_err(errors::err_to_py)?;
    Ok(Scheduler {
        inner: Arc::new(pruner),
    })
}

/// The `Patient` decorator (`atune.schedulers.Patient`).
///
/// Wraps another scheduler handle, suppressing its prune until a trial has gone
/// `patience` consecutive reports without improving its own best — the noisy-RL
/// dampener. `scheduler` is any other `atune.schedulers` handle; its inner
/// `Arc<dyn Scheduler>` is shared into the decorator.
#[pyfunction]
#[pyo3(name = "Patient", signature = (patience, scheduler))]
pub(crate) fn patient(patience: u32, scheduler: &Scheduler) -> Scheduler {
    let inner = Patient::new(patience, scheduler.inner());
    Scheduler {
        inner: Arc::new(inner),
    }
}

/// The Wilcoxon signed-rank pruner (`atune.schedulers.Wilcoxon`).
///
/// Prunes a trial significantly worse than the incumbent under a paired
/// signed-rank test at level `alpha`, once at least `min_pairs` reports have
/// been paired. `alpha` must lie strictly between `0` and `1`; anything else
/// (the endpoints, out-of-range values and `NaN`) surfaces the core error when
/// the scheduler is built.
///
/// **Neither keyword is Optuna's, and deliberately so.** Optuna's
/// `WilcoxonPruner(p_threshold=, n_startup_steps=)` names a *significance
/// threshold* and a *step count*; `min_pairs` is a count of paired
/// observations, which is not the same quantity as a number of startup steps —
/// two trials can exchange many steps and few pairs. Spelling them alike would
/// silently change a caller's intent, so these options keep atune's names (the
/// Optuna migration guide marks them as not aliased).
#[pyfunction]
#[pyo3(name = "Wilcoxon", signature = (*, alpha=0.05, min_pairs=5))]
pub(crate) fn wilcoxon(
    alpha: f64,
    // Deliberately not `n_startup_steps`: see the note above — a pair count is
    // not a step count.
    min_pairs: usize,
) -> PyResult<Scheduler> {
    let pruner = WilcoxonPruner::new()
        .with_alpha(alpha)
        .map_err(errors::err_to_py)?
        .with_min_pairs(min_pairs);
    Ok(Scheduler {
        inner: Arc::new(pruner),
    })
}

/// Population-based training (`atune.schedulers.Pbt`).
///
/// At every `interval` resource units, an underperformer (worst
/// `bottom_fraction`) exploits a random top performer (best `top_fraction`) and
/// explores by perturbing its scalar hyperparameters by `perturb_down`/
/// `perturb_up`. `frozen` names scalar *shape* parameters (an integer network
/// width) the explore step must never perturb, so a fork child inherits them
/// verbatim and the parent checkpoint still loads. `horizon` declares the
/// final report step: a report at or past it is recorded but never forks.
/// `tie_break` is `"strict"` (default: members tied with the reporter never
/// count against it, so a fully tied population never exploits) or `"seeded"`
/// (the reporter takes a reproducible random place among its ties).
/// `restart` makes every exploit a restart instead of a fork: `None` (default)
/// forks, `"fresh"` starts the child from scratch with the donor's mutated
/// configuration and no checkpoint, and `"shrink_perturb"` loads the donor's
/// checkpoint, then shrinks it by `shrink` (in `(0, 1]`) and adds noise of
/// scale `noise` (finite, non-negative); both are required for
/// `"shrink_perturb"` and rejected otherwise. The child reads its restart
/// from `Trial.restart`. A zero interval or horizon raises.
#[pyfunction]
#[pyo3(
    name = "Pbt",
    signature = (
        interval,
        *,
        bottom_fraction=0.2,
        top_fraction=0.2,
        perturb_down=0.8,
        perturb_up=1.2,
        frozen=None,
        horizon=None,
        tie_break="strict",
        restart=None,
        shrink=None,
        noise=None,
    )
)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one keyword of the Python factory"
)]
pub(crate) fn pbt(
    interval: u64,
    bottom_fraction: f64,
    top_fraction: f64,
    perturb_down: f64,
    perturb_up: f64,
    frozen: Option<Vec<String>>,
    horizon: Option<u64>,
    tie_break: &str,
    restart: Option<&str>,
    shrink: Option<f64>,
    noise: Option<f64>,
) -> PyResult<Scheduler> {
    use atune_facade::scheduler::{Pbt, Perturb};

    let ties = tie_break_from(tie_break)?;
    let mut scheduler = Pbt::try_new(interval)
        .map_err(errors::err_to_py)?
        .with_bottom_fraction(bottom_fraction)
        .with_top_fraction(top_fraction)
        .with_perturb(Perturb::new_with_factors(perturb_down, perturb_up))
        .with_tie_break(ties);
    if let Some(final_step) = horizon {
        if final_step == 0 {
            return Err(AtuneError::new_err(
                "a PBT horizon must be at least 1: step 0 is the start line, not a final report",
            ));
        }
        scheduler = scheduler.with_horizon(final_step);
    }
    if let Some(names) = frozen {
        scheduler = scheduler.with_frozen(names);
    }
    if let Some(mode) = restart_mode(restart, shrink, noise)? {
        scheduler = scheduler.with_restart(mode);
    }
    Ok(Scheduler {
        inner: Arc::new(scheduler),
    })
}

/// Population-based bandits (`atune.schedulers.Pb2`).
///
/// [`Pbt`](pbt)'s exploit — the same `interval`, quantiles, `frozen`,
/// `horizon`, `tie_break` and `restart` keywords — with an explore step that
/// maximizes a time-varying GP-UCB acquisition over the population's
/// improvement history instead of a random perturbation. `beta` fixes the UCB
/// weight (default: PB2's schedule), `candidates` is the seeded acquisition
/// candidate count (1 to 4096), `gp_exploit=False` uses the random
/// perturbation (the ablation's control arm), and `variance_aware=True` skips
/// an exploit whose deficit is within the field's fitness noise.
///
/// Six opt-in model fixes, all off by default so default output is unchanged:
/// `estimated_noise` fits the GP's observation noise; `round_time` counts GP
/// time in intervals so early data can be forgotten; `segments` reads one
/// improvement row per interval of every trial, roots included;
/// `start_fitness` (needs `segments`) adds the fitness a segment started from
/// as a GP input; `sibling_diversity` repels proposals from the configurations
/// already at the boundary and rejects duplicates; `trust_region` confines the
/// explore step to a unit-space box of that half-width around the parent (in
/// `(0, 1]`; the in-run controller uses `0.2`). Invalid settings raise.
#[pyfunction]
#[pyo3(
    name = "Pb2",
    signature = (
        interval,
        *,
        bottom_fraction=0.2,
        top_fraction=0.2,
        frozen=None,
        horizon=None,
        tie_break="strict",
        restart=None,
        shrink=None,
        noise=None,
        beta=None,
        candidates=256,
        gp_exploit=true,
        variance_aware=false,
        estimated_noise=false,
        round_time=false,
        segments=false,
        start_fitness=false,
        sibling_diversity=false,
        trust_region=None,
    )
)]
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "each argument is one keyword of the Python factory"
)]
pub(crate) fn pb2(
    interval: u64,
    bottom_fraction: f64,
    top_fraction: f64,
    frozen: Option<Vec<String>>,
    horizon: Option<u64>,
    tie_break: &str,
    restart: Option<&str>,
    shrink: Option<f64>,
    noise: Option<f64>,
    beta: Option<f64>,
    candidates: usize,
    gp_exploit: bool,
    variance_aware: bool,
    estimated_noise: bool,
    round_time: bool,
    segments: bool,
    start_fitness: bool,
    sibling_diversity: bool,
    trust_region: Option<f64>,
) -> PyResult<Scheduler> {
    let ties = tie_break_from(tie_break)?;
    validate_pb2_inputs(
        bottom_fraction,
        top_fraction,
        candidates,
        start_fitness,
        segments,
    )?;
    let mut scheduler = Pb2::try_new(interval)
        .map_err(errors::err_to_py)?
        .with_bottom_fraction(bottom_fraction)
        .with_top_fraction(top_fraction)
        .with_tie_break(ties)
        .with_candidates(candidates)
        .with_gp_exploit(gp_exploit)
        .with_variance_aware(variance_aware)
        .with_estimated_noise(estimated_noise)
        .with_round_time(round_time)
        .with_segments(segments)
        .with_start_fitness(start_fitness)
        .with_sibling_diversity(sibling_diversity);
    apply_pb2_beta(&mut scheduler, beta)?;
    apply_pb2_trust_region(&mut scheduler, trust_region)?;
    apply_pb2_horizon(&mut scheduler, horizon)?;
    apply_pb2_tail(&mut scheduler, frozen, restart, shrink, noise)?;
    Ok(Scheduler {
        inner: Arc::new(scheduler),
    })
}

fn apply_pb2_tail(
    scheduler: &mut Pb2,
    frozen: Option<Vec<String>>,
    restart: Option<&str>,
    shrink: Option<f64>,
    noise: Option<f64>,
) -> PyResult<()> {
    if let Some(names) = frozen {
        *scheduler = scheduler.clone().with_frozen(names);
    }
    if let Some(mode) = restart_mode(restart, shrink, noise)? {
        *scheduler = scheduler.clone().with_restart(mode);
    }
    Ok(())
}

fn validate_pb2_inputs(
    bottom_fraction: f64,
    top_fraction: f64,
    candidates: usize,
    start_fitness: bool,
    segments: bool,
) -> PyResult<()> {
    if !(bottom_fraction.is_finite() && top_fraction.is_finite()) {
        return Err(AtuneError::new_err(
            "bottom_fraction= and top_fraction= must be finite",
        ));
    }
    if candidates == 0 || candidates > MAX_CANDIDATES {
        return Err(AtuneError::new_err(format!(
            "candidates= must be in 1..={MAX_CANDIDATES}, got {candidates}"
        )));
    }
    if start_fitness && !segments {
        return Err(AtuneError::new_err(
            "start_fitness=True needs segments=True",
        ));
    }
    Ok(())
}

fn apply_pb2_beta(scheduler: &mut Pb2, beta: Option<f64>) -> PyResult<()> {
    if let Some(beta) = beta {
        if !(beta.is_finite() && beta >= 0.0) {
            return Err(AtuneError::new_err(format!(
                "beta= must be finite and non-negative, got {beta}"
            )));
        }
        *scheduler = scheduler.clone().with_beta(beta);
    }
    Ok(())
}

fn apply_pb2_trust_region(scheduler: &mut Pb2, radius: Option<f64>) -> PyResult<()> {
    if let Some(radius) = radius {
        if !(radius.is_finite() && radius > 0.0 && radius <= 1.0) {
            return Err(AtuneError::new_err(format!(
                "trust_region= must be in (0, 1], got {radius}"
            )));
        }
        *scheduler = scheduler.clone().with_trust_region(radius);
    }
    Ok(())
}

fn apply_pb2_horizon(scheduler: &mut Pb2, horizon: Option<u64>) -> PyResult<()> {
    if let Some(final_step) = horizon {
        if final_step == 0 {
            return Err(AtuneError::new_err(
                "a PB2 horizon must be at least 1: step 0 is the start line, not a final report",
            ));
        }
        *scheduler = scheduler.clone().with_horizon(final_step);
    }
    Ok(())
}

/// Freeze-thaw (`atune.schedulers.FreezeThaw`).
///
/// At every `interval` resource units, fits a three-parameter power law to the
/// trial's reported curve and **pauses** (raises `atune.Paused` from
/// `Trial.report`) a trial whose extrapolated asymptote is not in the top
/// `1/reduction_factor` of the field. When a work slot frees, it **resumes**
/// the paused trial with the best acquisition `asymptote + kappa * sigma`,
/// provided that optimistic asymptote could still beat the best completed
/// trial. A resumed trial reads its own last checkpoint from
/// `Trial.parent_checkpoint`/`Trial.parent_step` and should continue from it.
///
/// `min_points` is the curve length before a trial is modelled (at least 3;
/// smaller values are raised to 3), `reduction_factor` the promotion factor
/// (at least 2; smaller values are raised to 2), `kappa` the exploration coefficient
/// (negative values become 0, as does a non-finite one), and `objective` the
/// objective index modelled (an index the study lacks pauses nothing: the
/// study logs the scheduler's refusal and continues the trial). A
/// multi-objective study is never paused. A zero interval raises. The defaults are the Rust `FreezeThaw::try_new` defaults.
#[pyfunction]
#[pyo3(
    name = "FreezeThaw",
    signature = (
        interval,
        *,
        min_points=4,
        reduction_factor=2,
        kappa=1.0,
        objective=0,
    )
)]
pub(crate) fn freeze_thaw(
    interval: u64,
    min_points: usize,
    reduction_factor: u32,
    kappa: f64,
    objective: usize,
) -> PyResult<Scheduler> {
    let scheduler = FreezeThaw::try_new(interval)
        .map_err(errors::err_to_py)?
        .with_min_points(min_points)
        .with_reduction_factor(reduction_factor)
        .with_kappa(kappa)
        .with_objective(objective);
    Ok(Scheduler {
        inner: Arc::new(scheduler),
    })
}

/// `tie_break=`'s `"strict"` or `"seeded"`.
fn tie_break_from(tie_break: &str) -> PyResult<TieBreak> {
    use atune_facade::scheduler::TieBreak;
    match tie_break {
        "strict" => Ok(TieBreak::Strict),
        "seeded" => Ok(TieBreak::Seeded),
        other => Err(AtuneError::new_err(format!(
            "tie_break must be \"strict\" or \"seeded\", got {other:?}"
        ))),
    }
}

/// Validates `Pbt`'s and `Pb2`'s `restart=`, `shrink=` and `noise=` keywords
/// into a restart mode, `None` for the default fork.
fn restart_mode(
    restart: Option<&str>,
    shrink: Option<f64>,
    noise: Option<f64>,
) -> PyResult<Option<RestartMode>> {
    match restart {
        Some("shrink_perturb") => shrink_perturb_restart_mode(shrink, noise),
        Some(other) if other != "fresh" => Err(AtuneError::new_err(format!(
            "restart= must be None, \"fresh\" or \"shrink_perturb\", got {other:?}"
        ))),
        fresh_or_fork => fresh_restart_mode(fresh_or_fork, shrink, noise),
    }
}

fn shrink_perturb_restart_mode(
    shrink: Option<f64>,
    noise: Option<f64>,
) -> PyResult<Option<RestartMode>> {
    let (Some(shrink), Some(noise)) = (shrink, noise) else {
        return Err(AtuneError::new_err(
            "restart=\"shrink_perturb\" needs both shrink= and noise=",
        ));
    };
    validate_shrink_noise(shrink, noise)?;
    RestartMode::try_new_with_shrink_perturb(shrink, noise)
        .map(Some)
        .map_err(errors::err_to_py)
}

fn validate_shrink_noise(shrink: f64, noise: f64) -> PyResult<()> {
    if !(shrink > 0.0 && shrink <= 1.0) {
        return Err(AtuneError::new_err(format!(
            "shrink= must be in (0, 1], got {shrink}"
        )));
    }
    if !(noise.is_finite() && noise >= 0.0) {
        return Err(AtuneError::new_err(format!(
            "noise= must be finite and non-negative, got {noise}"
        )));
    }
    Ok(())
}

fn fresh_restart_mode(
    fresh_or_fork: Option<&str>,
    shrink: Option<f64>,
    noise: Option<f64>,
) -> PyResult<Option<RestartMode>> {
    if shrink.is_some() || noise.is_some() {
        let keyword = if shrink.is_some() {
            "shrink="
        } else {
            "noise="
        };
        return Err(AtuneError::new_err(format!(
            "{keyword} applies only to restart=\"shrink_perturb\""
        )));
    }
    Ok(fresh_or_fork.map(|_| RestartMode::Fresh))
}
