//! The opaque scheduler handle and its `atune.schedulers` factories.
//!
//! Mirrors the [`Sampler`](crate::sampler::Sampler) design: an opaque, immutable
//! handle carrying an `Arc<dyn Scheduler>` that `create_study(scheduler=...)`
//! consumes. A scheduler is the superset of a pruner — the pruners
//! (`Median`/`Percentile`/`Asha`/`Hyperband`/`Wilcoxon`), the `Patient`
//! decorator that wraps another handle, and the fork-capable population scheduler
//! `Pbt` (see [Samplers and
//! schedulers](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/)).
//!
//! Every built-in scheduler decides from the ask-time study view and persists no
//! state of its own, so — like the samplers — determinism is the study seed:
//! single-worker with a fixed seed is reproducible, and under parallelism a
//! scheduled study is *replayable*, not *pre-determined*.
//! (see [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! None of these factories takes a seed.

use std::sync::Arc;

use pyo3::prelude::*;

use crate::errors::{AtuneError, err_to_py};

/// An opaque, immutable handle to a configured core scheduler.
///
/// Produced by the `atune.schedulers` factories and consumed by
/// [`create_study`](crate::create_study). It carries an
/// `Arc<dyn Scheduler>`, which is `Send + Sync`, so the handle is freely shared —
/// and, crucially, so [`Patient`](patient) can wrap another handle.
#[pyclass(name = "Scheduler", frozen, module = "atune.schedulers")]
pub(crate) struct Scheduler {
    inner: Arc<dyn atune_facade::scheduler::Scheduler>,
}

impl Scheduler {
    /// The wrapped core scheduler, cloned (an `Arc` bump).
    pub(crate) fn inner(&self) -> Arc<dyn atune_facade::scheduler::Scheduler> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl Scheduler {
    /// A short, stable repr naming the handle.
    #[allow(clippy::unused_self, reason = "pyo3 requires `&self` on a `__repr__`")]
    fn __repr__(&self) -> &'static str {
        "<atune.schedulers.Scheduler>"
    }
}

/// Builds a [`MedianPruner`](atune_facade::scheduler::MedianPruner) handle,
/// shared by the `Median` and `Percentile` factories.
///
/// `percentile` is **not** a distinct type: `Some(p)` starts from
/// `MedianPruner::percentile(p)?`, `None` from the plain `MedianPruner::new()`.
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
        Some(p) => MedianPruner::percentile(p).map_err(err_to_py)?,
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
    let pruner =
        atune_facade::scheduler::AshaPruner::new(min_resource, max_resource, reduction_factor)
            .map_err(err_to_py)?;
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
    let pruner =
        atune_facade::scheduler::HyperbandPruner::new(min_resource, max_resource, reduction_factor)
            .map_err(err_to_py)?;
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
    let inner = atune_facade::scheduler::Patient::new(patience, scheduler.inner());
    Scheduler {
        inner: Arc::new(inner),
    }
}

/// The Wilcoxon signed-rank pruner (`atune.schedulers.Wilcoxon`).
///
/// Prunes a trial significantly worse than the incumbent under a paired
/// signed-rank test at level `alpha`, once at least `min_pairs` reports have
/// been paired.
///
/// **Neither keyword is Optuna's, and deliberately so.** Optuna's
/// `WilcoxonPruner(p_threshold=, n_startup_steps=)` names a *significance
/// threshold* and a *step count*; `min_pairs` is a count of paired
/// observations, which is not the same quantity as a number of startup steps —
/// two trials can exchange many steps and few pairs. Spelling them alike would
/// be a silent semantic mismatch under a compatibility banner, so they keep
/// atune's names (the Optuna migration guide marks them as not aliased).
#[pyfunction]
#[pyo3(name = "Wilcoxon", signature = (*, alpha=0.05, min_pairs=5))]
pub(crate) fn wilcoxon(
    alpha: f64,
    // Deliberately not `n_startup_steps`: see the note above — a pair count is
    // not a step count.
    min_pairs: usize,
) -> Scheduler {
    let pruner = atune_facade::scheduler::WilcoxonPruner::new()
        .with_alpha(alpha)
        .with_min_pairs(min_pairs);
    Scheduler {
        inner: Arc::new(pruner),
    }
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
/// (the reporter takes a reproducible random place among its ties). A zero
/// interval or horizon raises.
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
    )
)]
#[allow(
    clippy::needless_pass_by_value,
    reason = "pyo3 extracts the frozen names into an owned Vec"
)]
#[allow(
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
) -> PyResult<Scheduler> {
    use atune_facade::scheduler::{Pbt, Perturb, TieBreak};

    let ties = match tie_break {
        "strict" => TieBreak::Strict,
        "seeded" => TieBreak::Seeded,
        other => {
            return Err(AtuneError::new_err(format!(
                "tie_break must be \"strict\" or \"seeded\", got {other:?}"
            )));
        }
    };

    let mut scheduler = Pbt::new(interval)
        .map_err(err_to_py)?
        .with_bottom_fraction(bottom_fraction)
        .with_top_fraction(top_fraction)
        .with_perturb(Perturb::factors(perturb_down, perturb_up))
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
    Ok(Scheduler {
        inner: Arc::new(scheduler),
    })
}
