"""Optuna's ``optuna.importance`` functions for atune studies.

With the default evaluator, :func:`get_param_importances` uses atune's
PED-ANOVA through :meth:`atune.Study.param_importance` with
``conditional=True``. This is Optuna 5's default evaluator and needs no Optuna
installation. Passing ``evaluator`` or ``target`` runs real Optuna on an
in-memory study snapshot. The evaluator classes are also loaded from Optuna
when requested; install ``atune[optuna]`` to use them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import _delegate

# Optuna's own submodules (``optuna.storages.journal``, ``optuna.samplers.nsgaii``,
# ...) import through this name; see ``atune.optuna._OptunaSubmodules``.
__path__: list[str] = []

__all__ = ["get_param_importances"]


def get_param_importances(
    study: Any,
    *,
    evaluator: Any = None,
    params: list[str] | None = None,
    target: Callable[[Any], float] | None = None,
    normalize: bool = True,
) -> dict[str, float]:
    """Parameter importances, most important first."""
    if _on_optuna_importance(study, evaluator, target):
        optuna_importance = _delegate.optuna_module("optuna.importance")
        return optuna_importance.get_param_importances(
            _delegate.snapshot(study),
            evaluator=evaluator,
            params=params,
            target=target,
            normalize=normalize,
        )
    native = getattr(study, "_atune_study", study)
    if len(native.directions) > 1:
        raise ValueError(
            "If the `study` is being used for multi-objective optimization, "
            "please specify the `target`."
        )
    # PED-ANOVA scores each parameter on its own, so selecting a subset and
    # renormalizing equals scoring only that subset.
    scores = native.param_importance(0, normalize=False, conditional=True)
    return _selected_scores(scores, params, normalize)


def _on_optuna_importance(study: Any, evaluator: Any, target: Any) -> bool:
    """Whether Optuna computes the importances: its evaluator, a target, or its study."""
    return (
        evaluator is not None
        or target is not None
        or "_optuna_study" in getattr(study, "__dict__", {})
    )


def _selected_scores(
    scores: dict[str, float], params: list[str] | None, normalize: bool
) -> dict[str, float]:
    """``params``' scores (all by default), normalized to sum 1, most important first."""
    if params is not None:
        missing = [name for name in params if name not in scores]
        if missing:
            raise ValueError(f"Parameters {missing} were not found in the study.")
        scores = {name: scores[name] for name in params}
    if normalize:
        total = sum(scores.values())
        if total > 0:
            scores = {name: value / total for name, value in scores.items()}
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


def __getattr__(name: str) -> Any:
    return _delegate.attribute("optuna.importance", name)
