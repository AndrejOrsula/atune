//! The live `Trial` handle: the bridge from Python objective code to a
//! borrowed, `&mut` core `TrialCtx`.
//!
//! # The soundness problem
//!
//! `TrialCtx<'a>` borrows the study and is used through `&mut`; a `#[pyclass]`
//! must be `'static` and is reference-counted, so it can outlive the borrow (a
//! Python objective may stash the `Trial` in a global). Two devices make the
//! bridge sound:
//!
//! 1. **`#[pyclass(unsendable)]`** — the object is never *accessed* on a thread
//!    other than the worker that created it, so the raw pointer is never
//!    dereferenced elsewhere. (Its Python refcount *can* be held cross-thread —
//!    a raised exception's traceback pins the `Trial` argument, so under
//!    `n_jobs > 1` the final drop may be attempted on the main thread. pyo3's
//!    unsendable guard turns that wrong-thread drop into a *skipped* drop:
//!    memory-safe, but it leaks the small `Rc<Cell<bool>>` and writes one
//!    `unsendable ... dropped on another thread` line to `sys.unraisablehook`.
//!    A cosmetic edge of the parallel error path, not a soundness hole — the
//!    pointer is never dereferenced off-thread, which is what matters.)
//! 2. **A liveness guard** — a shared `Rc<Cell<bool>>` the owner flips to
//!    `false` *before* the `TrialCtx` is moved or dropped. Every method checks
//!    it first (see [`Trial::ctx_mut`]); a stashed, expired handle therefore
//!    raises `AtuneError` cleanly instead of dereferencing freed memory (the
//!    expired-trial guard).
//!
//! The single hand-written `unsafe` in this file is the pointer dereference in
//! [`Trial::ctx_mut`]; its `// SAFETY:` comment carries the proof.

use std::cell::Cell;
use std::ptr::NonNull;
use std::rc::Rc;

use atune_facade::objective::TrialCtx;
use atune_facade::seed::Stream;
use atune_facade::space::Distribution;
use pyo3::prelude::*;
use pyo3::types::PyAny;

use crate::errors::{AtuneError, err_to_py};

/// The handle a Python objective receives for the trial under evaluation.
///
/// Every method borrows the underlying `TrialCtx` through [`ctx_mut`], which
/// raises `AtuneError` once the trial has ended.
#[pyclass(unsendable, name = "Trial", module = "atune")]
pub(crate) struct Trial {
    /// A lifetime-erased pointer to the worker's (or the study's parked)
    /// `TrialCtx`. Only ever dereferenced while [`alive`](Self::alive) is true.
    ctx: NonNull<TrialCtx<'static>>,
    /// The liveness token, shared with the owner that created this handle. The
    /// owner sets it to `false` before the `TrialCtx` goes away; because it is
    /// an `Rc`, it stays readable even after the owner and the ctx are gone.
    alive: Rc<Cell<bool>>,
}

impl Trial {
    /// Builds a handle over `ctx`, returning it alongside a clone of its
    /// liveness token so the owner can retire the handle.
    ///
    /// The pointer's element lifetime is erased from `'a` to `'static` with two
    /// safe pointer reinterpretations ([`NonNull::from`] + [`NonNull::cast`]) —
    /// no `unsafe` is needed to *form* the pointer, only to dereference it.
    pub(crate) fn new(ctx: &mut TrialCtx<'_>) -> (Self, Rc<Cell<bool>>) {
        let ptr: NonNull<TrialCtx<'static>> = NonNull::from(ctx).cast();
        let alive = Rc::new(Cell::new(true));
        (
            Self {
                ctx: ptr,
                alive: Rc::clone(&alive),
            },
            alive,
        )
    }

    /// Borrows the underlying context, or raises if the trial has expired.
    #[allow(
        unsafe_code,
        clippy::mut_from_ref,
        reason = "the &mut is derived from a raw pointer; soundness is argued below, not by the borrow checker"
    )]
    fn ctx_mut(&self) -> PyResult<&mut TrialCtx<'static>> {
        if !self.alive.get() {
            return Err(AtuneError::new_err(
                "this trial is no longer active: its objective has already returned to atune",
            ));
        }
        // SAFETY: `alive` is `true`, so the referent `TrialCtx` is still live —
        // its owner (the optimize worker's stack ctx, or the `Study`'s parked
        // `Box`) clears `alive` to `false` before the ctx is moved into a
        // `tell*` call or dropped. `#[pyclass(unsendable)]` guarantees this
        // method only runs on the owning thread, so the pointer is being
        // dereferenced where its referent lives. No other reference to the ctx
        // is live: the suggest/report methods never re-enter Python, so trial
        // method calls do not nest, and the single-threaded guarantee means the
        // `&mut` returned here is the only borrow in existence for the duration
        // of one method call.
        Ok(unsafe { &mut *self.ctx.as_ptr() })
    }
}

#[pymethods]
impl Trial {
    /// Suggests a float in `[low, high]`.
    ///
    /// `log=True` samples uniformly in the logarithm; `step` discretizes onto a
    /// grid anchored at `low`. A log-and-step combination is rejected by the
    /// core, faithfully surfaced as `AtuneError`.
    #[pyo3(signature = (name, low, high, *, log=false, step=None))]
    fn suggest_float(
        &self,
        name: &str,
        low: f64,
        high: f64,
        log: bool,
        step: Option<f64>,
    ) -> PyResult<f64> {
        let dist = Distribution::new_float(low, high, log, step).map_err(err_to_py)?;
        let value = self.ctx_mut()?.suggest(name, &dist).map_err(err_to_py)?;
        value
            .as_f64()
            .ok_or_else(|| AtuneError::new_err(format!("parameter `{name}` is not a float")))
    }

    /// Suggests an integer in `[low, high]`.
    ///
    /// `log=True` samples uniformly in the logarithm (and forces `step=1`);
    /// `step` discretizes onto a grid anchored at `low`.
    #[pyo3(signature = (name, low, high, *, log=false, step=1))]
    fn suggest_int(&self, name: &str, low: i64, high: i64, log: bool, step: i64) -> PyResult<i64> {
        let dist = Distribution::new_int(low, high, log, step).map_err(err_to_py)?;
        let value = self.ctx_mut()?.suggest(name, &dist).map_err(err_to_py)?;
        value
            .as_i64()
            .ok_or_else(|| AtuneError::new_err(format!("parameter `{name}` is not an integer")))
    }

    /// Suggests one of `choices`, returning the **original** chosen object.
    ///
    /// Choices are stored by their `str(x)` label; the returned value is
    /// `choices[index]`, so a caller gets back exactly the Python object it
    /// passed in. Empty choice lists are rejected.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "pyo3 extracts the choice list into an owned Vec"
    )]
    fn suggest_categorical(
        &self,
        py: Python<'_>,
        name: &str,
        choices: Vec<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if choices.is_empty() {
            return Err(AtuneError::new_err(format!(
                "parameter `{name}` has no choices to suggest from"
            )));
        }
        let labels = choices
            .iter()
            .map(|choice| crate::convert::choice_label(choice.bind(py)))
            .collect::<PyResult<Vec<String>>>()?;
        let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let index = self
            .ctx_mut()?
            .suggest_cat(name, &label_refs)
            .map_err(err_to_py)?;
        choices
            .get(index)
            .map(|choice| choice.clone_ref(py))
            .ok_or_else(|| {
                AtuneError::new_err(format!(
                    "parameter `{name}`: chosen index {index} is out of range"
                ))
            })
    }

    /// Suggests a boolean.
    fn suggest_bool(&self, name: &str) -> PyResult<bool> {
        let value = self
            .ctx_mut()?
            .suggest(name, &Distribution::boolean())
            .map_err(err_to_py)?;
        value
            .as_bool()
            .ok_or_else(|| AtuneError::new_err(format!("parameter `{name}` is not a boolean")))
    }

    /// Reports an intermediate `value` at resource `step`.
    ///
    /// Raises `atune.Pruned` (or `atune.Paused`) when the scheduler decides to
    /// stop the trial — the sentinel is meant to propagate out of the objective
    /// (see [Prune and
    /// schedule](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)).
    fn report(&self, step: u64, value: f64) -> PyResult<()> {
        self.ctx_mut()?.report(step, &[value]).map_err(err_to_py)
    }

    /// Whether the trial should stop now (pruned or paused).
    ///
    /// Returns a bool rather than raising, so it reads naturally in an `if`.
    fn should_stop(&self) -> PyResult<bool> {
        match self.ctx_mut()?.should_stop() {
            Ok(()) => Ok(false),
            Err(error) if error.is_pruned() || error.is_paused() => Ok(true),
            Err(error) => Err(err_to_py(error)),
        }
    }

    /// Records a checkpoint **reference** (an opaque string atune never reads)
    /// at resource `step`, for a later fork or resume to start from.
    fn record_checkpoint(&self, step: u64, reference: String) -> PyResult<()> {
        self.ctx_mut()?
            .record_checkpoint(step, reference)
            .map_err(err_to_py)
    }

    /// The checkpoint reference this trial should start from, if any (a forked
    /// child inherits its parent's; a resumed trial inherits its own).
    #[getter]
    fn parent_checkpoint(&self) -> PyResult<Option<String>> {
        Ok(self.ctx_mut()?.parent_checkpoint().map(ToOwned::to_owned))
    }

    /// The resource step [`parent_checkpoint`](Trial::parent_checkpoint) was
    /// recorded at, if this trial starts from one.
    #[getter]
    fn parent_step(&self) -> PyResult<Option<u64>> {
        Ok(self.ctx_mut()?.parent_step())
    }

    /// The CRN-aware seed the current replicate must run its environment under.
    ///
    /// This is the payload of the multi-seed RL protocol: inside a fan
    /// (`create_study(n_seeds=k)`) it is replicate *j*'s seed — **common across
    /// trials** under the default `pairing="paired"`, so trial *i* and trial
    /// *i + 1* evaluate their replicate *j* under identical randomness
    /// (common-random-numbers variance reduction). Outside a fan it is exactly
    /// [`seed("objective")`](Trial::seed). A reproducible objective seeds its RNG
    /// (environment, network init, …) from **this**, never ambient entropy.
    #[getter]
    fn replicate_seed(&self) -> PyResult<u64> {
        Ok(self.ctx_mut()?.replicate_seed())
    }

    /// The 0-based index of the replicate under evaluation, or `None` outside a
    /// multi-seed fan (an ordinary single-seed evaluation).
    #[getter]
    fn replicate_index(&self) -> PyResult<Option<u32>> {
        Ok(self.ctx_mut()?.replicate_index())
    }

    /// A reproducible seed for one of this trial's random streams.
    ///
    /// `stream` selects the stream: `"objective"` (the default — the objective's
    /// own randomness), `"sampler"`, or `"scheduler"`. The seed is a pure
    /// function of `(study seed, trial number, stream)`, so it does not depend on
    /// which worker ran the trial — an objective that seeds its RNG from it is
    /// reproducible, and must never fall back to ambient entropy. Prefer
    /// [`replicate_seed`](Trial::replicate_seed) for the environment seed of a
    /// multi-seed study.
    #[pyo3(signature = (stream="objective"))]
    fn seed(&self, stream: &str) -> PyResult<u64> {
        let stream = match stream {
            "objective" => Stream::Objective,
            "sampler" => Stream::Sampler,
            "scheduler" => Stream::Scheduler,
            other => {
                return Err(AtuneError::new_err(format!(
                    "unknown seed stream {other:?}: expected \"objective\", \"sampler\" or \
                     \"scheduler\""
                )));
            }
        };
        Ok(self.ctx_mut()?.seed(stream))
    }
}
