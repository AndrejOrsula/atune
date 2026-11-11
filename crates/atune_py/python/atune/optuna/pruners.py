"""Optuna's pruner classes, run by atune.

Each class records Optuna's keywords and builds the matching
:mod:`atune.schedulers` handle, so pruning runs in atune's Rust scheduler.
Three kinds of pruner run differently:

* :class:`ThresholdPruner` and any subclass of :class:`BasePruner` that
  implements Optuna's ``prune(study, trial)`` are evaluated in Python, on the
  atune study, each time the objective calls ``trial.should_prune()``.
* ``SuccessiveHalvingPruner(min_resource="auto")`` and
  ``HyperbandPruner(max_resource="auto")`` (Optuna's defaults) estimate the
  resource from the first completed trial, as Optuna does, and prune from then
  on.
* A keyword atune cannot honor (``interval_steps != 1``, ``bootstrap_count``,
  ...) is never ignored: the study runs on real Optuna instead and warns once
  (see :func:`atune.optuna.set_fallback`).

An :mod:`atune.schedulers` handle is also accepted wherever these classes are,
which is how atune's pause-and-fork schedulers reach a facade study.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import atune as _atune

from . import _delegate
from ._compat import OptunaCompatMeta

# Optuna's own submodules (``optuna.storages.journal``, ``optuna.samplers.nsgaii``,
# ...) import through this name; see ``atune.optuna._OptunaSubmodules``.
__path__: list[str] = []

__all__ = [
    "BasePruner",
    "HyperbandPruner",
    "MedianPruner",
    "NopPruner",
    "PatientPruner",
    "PercentilePruner",
    "SuccessiveHalvingPruner",
    "ThresholdPruner",
    "WilcoxonPruner",
]

# Optuna's successive-halving ladder has no top rung. atune's needs one, so the
# facade puts it this many reduction steps above the bottom rung; no trial
# reports that far in practice, so the ladder behaves as unbounded.
_UNBOUNDED_RUNGS = 30


class BasePruner(metaclass=OptunaCompatMeta):
    """Base class of the facade's pruners, with Optuna's pruner interface.

    Subclass it and implement :meth:`prune` for a custom pruner: the facade
    calls ``prune(study, trial)`` from ``trial.should_prune()`` with the atune
    study and a snapshot of the running trial, as Optuna does.
    """

    def prune(self, study: Any, trial: Any) -> bool:
        """Whether to prune ``trial``; a custom pruner overrides this."""
        raise NotImplementedError(f"{type(self).__name__} must implement prune")

    def _needs(self, owner: str, keyword: str, hint: str) -> None:
        """Record that this configuration needs Optuna (the first reason wins)."""
        self.__dict__.setdefault("_needs_optuna", (f"{owner}({keyword}=...)", hint))

    def _build(self) -> Any:
        """The atune scheduler handle, or ``None`` when atune runs no scheduler."""
        return None

    def _in_python(self) -> bool:
        """Whether ``prune`` runs in Python rather than in an atune scheduler."""
        return type(self)._build is BasePruner._build and type(self).prune is not (
            BasePruner.prune
        )

    def _resolve(self, trials: Iterable[Any]) -> bool:
        """Fix an ``"auto"`` resource from finished ``trials``; ``True`` once fixed."""
        return True

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class NopPruner(BasePruner):
    """Never prunes."""

    def prune(self, study: Any, trial: Any) -> bool:
        return False

    def _in_python(self) -> bool:
        return False


def _check_interval(pruner: BasePruner, owner: str, interval_steps: int) -> None:
    if interval_steps != 1:
        pruner._needs(
            owner, "interval_steps", "leave it at 1; atune checks every reported step"
        )


class MedianPruner(BasePruner):
    """Median stopping (:func:`atune.schedulers.Median`)."""

    def __init__(
        self,
        n_startup_trials: int = 5,
        n_warmup_steps: int = 0,
        interval_steps: int = 1,
        *,
        n_min_trials: int = 1,
    ) -> None:
        _check_interval(self, "MedianPruner", interval_steps)
        self._options = {
            "n_startup_trials": n_startup_trials,
            "n_warmup_steps": n_warmup_steps,
            "n_min_trials": n_min_trials,
        }

    def _build(self) -> Any:
        return _atune.schedulers.Median(**self._options)


class PercentilePruner(BasePruner):
    """Percentile stopping (:func:`atune.schedulers.Percentile`)."""

    def __init__(
        self,
        percentile: float,
        n_startup_trials: int = 5,
        n_warmup_steps: int = 0,
        interval_steps: int = 1,
        *,
        n_min_trials: int = 1,
    ) -> None:
        _check_interval(self, "PercentilePruner", interval_steps)
        self._percentile = percentile
        self._options = {
            "n_startup_trials": n_startup_trials,
            "n_warmup_steps": n_warmup_steps,
            "n_min_trials": n_min_trials,
        }

    def _build(self) -> Any:
        return _atune.schedulers.Percentile(self._percentile, **self._options)


def _completed_last_steps(trials: Iterable[Any]) -> list[int]:
    from .trial import TrialState, _state

    return [
        trial.last_step
        for trial in trials
        if _state(trial.state) == TrialState.COMPLETE and trial.last_step is not None
    ]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class SuccessiveHalvingPruner(BasePruner):
    """Asynchronous successive halving (:func:`atune.schedulers.Asha`).

    ``min_resource="auto"`` (the default) is estimated as Optuna estimates it:
    one hundredth of the last step of the first completed trial, at least 1.
    Until a trial completes, nothing is pruned. ``min_early_stopping_rate``
    raises the bottom rung by that many reduction steps, which is how Optuna
    defines it.
    """

    def __init__(
        self,
        min_resource: str | int = "auto",
        reduction_factor: int = 4,
        min_early_stopping_rate: int = 0,
        bootstrap_count: int = 0,
    ) -> None:
        if not _is_int(min_resource) and min_resource != "auto":
            raise ValueError(
                f"The value of `min_resource` is {min_resource}, "
                "but must be either `min_resource` >= 1 or 'auto'"
            )
        if bootstrap_count != 0:
            self._needs("SuccessiveHalvingPruner", "bootstrap_count", "leave it at 0")
        self._min_resource: int | None = (
            min_resource if _is_int(min_resource) else None  # type: ignore[assignment]
        )
        self._reduction_factor = reduction_factor
        self._min_early_stopping_rate = min_early_stopping_rate

    def _resolve(self, trials: Iterable[Any]) -> bool:
        if self._min_resource is None:
            steps = _completed_last_steps(trials)
            if not steps:
                return False
            self._min_resource = max(max(steps) // 100, 1)
        return True

    def _build(self) -> Any:
        if self._min_resource is None:
            return None
        bottom = (
            self._min_resource * self._reduction_factor**self._min_early_stopping_rate
        )
        rungs = _UNBOUNDED_RUNGS
        top = bottom * self._reduction_factor**rungs
        while top > 2**62 and rungs > 1:  # stay inside atune's u64 step range
            rungs -= 1
            top = bottom * self._reduction_factor**rungs
        return _atune.schedulers.Asha(
            bottom, top, reduction_factor=self._reduction_factor
        )

    def _in_python(self) -> bool:
        return False


class HyperbandPruner(BasePruner):
    """Hyperband (:func:`atune.schedulers.Hyperband`).

    ``max_resource="auto"`` (the default) is estimated as Optuna estimates it:
    the last step of the first completed trial plus one. Until a trial
    completes, nothing is pruned.
    """

    def __init__(
        self,
        min_resource: int = 1,
        max_resource: str | int = "auto",
        reduction_factor: int = 3,
        bootstrap_count: int = 0,
    ) -> None:
        if not _is_int(max_resource) and max_resource != "auto":
            raise ValueError(
                "The 'max_resource' should be integer or 'auto'. "
                f"But max_resource = {max_resource}"
            )
        if bootstrap_count != 0:
            self._needs("HyperbandPruner", "bootstrap_count", "leave it at 0")
        self._min_resource = min_resource
        self._max_resource: int | None = (
            max_resource if _is_int(max_resource) else None  # type: ignore[assignment]
        )
        self._reduction_factor = reduction_factor

    def _resolve(self, trials: Iterable[Any]) -> bool:
        if self._max_resource is None:
            steps = _completed_last_steps(trials)
            if not steps:
                return False
            self._max_resource = max(steps) + 1
        return True

    def _build(self) -> Any:
        if self._max_resource is None:
            return None
        return _atune.schedulers.Hyperband(
            self._min_resource,
            max(self._max_resource, self._min_resource),
            reduction_factor=self._reduction_factor,
        )

    def _in_python(self) -> bool:
        return False


class PatientPruner(BasePruner):
    """Patience decorator (:func:`atune.schedulers.Patient`) around another pruner."""

    def __init__(
        self, wrapped_pruner: BasePruner | None, patience: int, min_delta: float = 0.0
    ) -> None:
        if wrapped_pruner is None:
            self._needs(
                "PatientPruner",
                "wrapped_pruner",
                "wrap a pruner, e.g. PatientPruner(MedianPruner(), patience)",
            )
        elif not isinstance(wrapped_pruner, _atune.schedulers.Scheduler):
            inner = wrapped_pruner.__dict__.get("_needs_optuna")
            if inner is not None:
                self._needs_optuna = inner
            elif wrapped_pruner._in_python() or isinstance(wrapped_pruner, NopPruner):
                self._needs(
                    "PatientPruner",
                    "wrapped_pruner",
                    "wrap one of the Median, Percentile, SuccessiveHalving, Hyperband "
                    "or Wilcoxon pruners",
                )
        if min_delta != 0.0:
            self._needs(
                "PatientPruner",
                "min_delta",
                "leave it at 0.0; atune counts any non-improvement",
            )
        self._wrapped = wrapped_pruner
        self._patience = patience

    def _resolve(self, trials: Iterable[Any]) -> bool:
        wrapped = self._wrapped
        return not isinstance(wrapped, BasePruner) or wrapped._resolve(trials)

    def _build(self) -> Any:
        inner = _build(self._wrapped)
        if inner is None:
            return None
        return _atune.schedulers.Patient(self._patience, inner)

    def _in_python(self) -> bool:
        return False


class WilcoxonPruner(BasePruner):
    """Wilcoxon signed-rank pruning (:func:`atune.schedulers.Wilcoxon`).

    ``p_threshold`` is atune's ``alpha``. ``n_startup_steps`` counts steps and
    atune's ``min_pairs`` counts paired reports, so a value other than
    Optuna's default runs the study on Optuna; pass
    ``atune.schedulers.Wilcoxon(min_pairs=...)`` to tune it on atune.
    """

    def __init__(self, *, p_threshold: float = 0.1, n_startup_steps: int = 2) -> None:
        if n_startup_steps != 2:
            self._needs(
                "WilcoxonPruner",
                "n_startup_steps",
                "pass atune.schedulers.Wilcoxon(alpha=..., min_pairs=...) as pruner",
            )
        self._alpha = p_threshold

    def _build(self) -> Any:
        return _atune.schedulers.Wilcoxon(alpha=self._alpha)


def _threshold_bounds(lower: Any, upper: Any) -> tuple[float, float]:
    """``ThresholdPruner``'s bounds as floats, refused as Optuna refuses them."""
    if lower is None and upper is None:
        raise TypeError("Either lower or upper must be specified.")
    for bound in (lower, upper):
        if bound is not None and not isinstance(bound, (int, float)):
            raise TypeError(
                f"The `value` argument is of type '{type(bound).__name__}' but "
                "supposed to be a float."
            )
    lower_bound = -math.inf if lower is None else float(lower)
    upper_bound = math.inf if upper is None else float(upper)
    if lower_bound > upper_bound:
        raise ValueError("lower should be smaller than upper.")
    return lower_bound, upper_bound


def _check_threshold_steps(n_warmup_steps: int, interval_steps: int) -> None:
    """Refuse ``ThresholdPruner`` step settings as Optuna does."""
    if n_warmup_steps < 0:
        raise ValueError(
            f"Number of warmup steps cannot be negative but got {n_warmup_steps}."
        )
    if interval_steps < 1:
        raise ValueError(
            f"Pruning interval steps must be at least 1 but got {interval_steps}."
        )


class ThresholdPruner(BasePruner):
    """Prune when the latest reported value leaves ``[lower, upper]`` or is NaN.

    Evaluated in Python on the atune study, as Optuna defines it.
    """

    def __init__(
        self,
        lower: float | None = None,
        upper: float | None = None,
        n_warmup_steps: int = 0,
        interval_steps: int = 1,
    ) -> None:
        self._lower, self._upper = _threshold_bounds(lower, upper)
        _check_threshold_steps(n_warmup_steps, interval_steps)
        self._n_warmup_steps = n_warmup_steps
        self._interval_steps = interval_steps

    def prune(self, study: Any, trial: Any) -> bool:
        step = trial.last_step
        if step is None or step < self._n_warmup_steps:
            return False
        if not _first_report_in_interval(
            step, trial.intermediate_values, self._n_warmup_steps, self._interval_steps
        ):
            return False
        latest = trial.intermediate_values[step]
        return math.isnan(latest) or not self._lower <= latest <= self._upper

    def _in_python(self) -> bool:
        return True


def _first_report_in_interval(
    step: int, reported: Iterable[int], n_warmup_steps: int, interval_steps: int
) -> bool:
    """Whether ``step`` is the first report at or after its pruning checkpoint.

    Checkpoints sit at ``n_warmup_steps + k * interval_steps``; a check
    postponed because nothing was reported at a checkpoint runs at the next
    report, as Optuna's interval rule does.
    """
    checkpoint = (
        n_warmup_steps + (step - n_warmup_steps) // interval_steps * interval_steps
    )
    previous = max((s for s in reported if s != step), default=-1)
    return previous < checkpoint


def _build(pruner: Any) -> Any:
    """Return the atune scheduler handle for a facade pruner, handle or ``None``."""
    if pruner is None:
        return MedianPruner()._build()
    if isinstance(pruner, _atune.schedulers.Scheduler):
        return pruner
    if isinstance(pruner, BasePruner):
        return pruner._build()
    if callable(getattr(pruner, "prune", None)):
        return None  # a duck-typed custom pruner, evaluated in Python
    raise TypeError(
        f"pruner must be an atune.optuna pruner or an atune.schedulers handle, got {pruner!r}"
    )


def _python_pruner(pruner: Any) -> Any:
    """The pruner whose ``prune`` runs in Python for this study, or ``None``."""
    if pruner is None or isinstance(pruner, _atune.schedulers.Scheduler):
        return None
    if isinstance(pruner, BasePruner):
        return pruner if pruner._in_python() else None
    return pruner if callable(getattr(pruner, "prune", None)) else None


__getattr__ = _delegate.forwarder("optuna.pruners")
