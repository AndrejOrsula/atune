"""Copy atune history into an in-memory Optuna study for read-only tools.

Install ``atune[optuna]`` to call :func:`to_optuna_study`; importing this
module does not load Optuna. The package re-exports the function from
``atune.optuna``.
"""

from __future__ import annotations

import math as _math
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from typing import Any

    import optuna
    from atune import Study

__all__ = ["to_optuna_study"]


def to_optuna_study(study: Study) -> optuna.Study:
    """Return an independent in-memory copy for Optuna reading tools.

    Changes, including optimization, never write back to atune. Concurrent
    writers are not locked, so stop them before copying if attributes and trials
    must represent one instant.

    Paused trials become ``RUNNING``. Parameter and choice types are preserved,
    except equal Python choices (such as ``1`` and ``True``), which use labels.
    Booleans remain categorical. Constraints use the ``constraints`` system
    attribute. Multi-objective intermediate reports keep objective zero. Trial
    ranges, numbers, values, directions and JSON user attributes are copied;
    NaN objectives become ``FAIL`` with diagnostic attributes. Optuna assigns
    fresh timestamps.

    Worker, retry, checkpoint, lineage and per-seed data are omitted. Optuna's
    float representation limits integer parameters above 2**53. The copy cannot
    run Optuna optimization or interoperate with Optuna storage.

    Args:
        study: An atune study, read through its public Python accessors, or
            the ``atune.optuna`` facade's study wrapping one.

    Returns:
        An in-memory Optuna study with trials in source-number order.

    Raises:
        ImportError: Install ``atune[optuna]`` when Optuna is unavailable.
        ValueError: Source trial numbers are not contiguous and zero-based.
    """
    # The facade's Study wraps a native study; read the native one.
    study = getattr(study, "_atune_study", study)
    try:
        import optuna as target
    except ModuleNotFoundError as error:
        if error.name != "optuna":
            raise
        raise ImportError(
            "to_optuna_study requires Optuna; install the optional extra: "
            "pip install 'atune[optuna]'"
        ) from error

    # Same mappings as atune/src/optuna_compat/{mapping,mod,rdb}.rs.
    states = {
        "waiting": target.trial.TrialState.WAITING,
        "running": target.trial.TrialState.RUNNING,
        "paused": target.trial.TrialState.RUNNING,
        "complete": target.trial.TrialState.COMPLETE,
        "pruned": target.trial.TrialState.PRUNED,
        "failed": target.trial.TrialState.FAIL,
    }
    directions = {
        "minimize": target.study.StudyDirection.MINIMIZE,
        "maximize": target.study.StudyDirection.MAXIMIZE,
    }
    trials = study.trials
    if [trial.number for trial in trials] != list(range(len(trials))):
        raise ValueError("atune trial numbers must be contiguous and zero-based")
    copied = target.create_study(
        storage=target.storages.InMemoryStorage(),
        directions=[directions[direction] for direction in study.directions],
        study_name=study.name,
    )
    for key, value in study.user_attrs.items():
        copied.set_user_attr(key, value)

    templates = [_trial_template(target, trial, states) for trial in trials]
    copied.add_trials(templates)
    return copied


def _optuna_distribution(
    target: Any, description: dict[str, Any]
) -> optuna.distributions.BaseDistribution:
    """The Optuna distribution for one atune distribution description."""
    kind = description["kind"]
    if kind in ("float", "int"):
        build = (
            target.distributions.FloatDistribution
            if kind == "float"
            else target.distributions.IntDistribution
        )
        return build(
            low=description["low"],
            high=description["high"],
            log=description["log"],
            step=description["step"],
        )
    if kind == "categorical":
        return target.distributions.CategoricalDistribution(description["choices"])
    if kind == "bool":
        return target.distributions.CategoricalDistribution([False, True])
    raise ValueError(f"unsupported atune distribution kind: {kind!r}")


def _trial_distributions(
    target: Any, trial: Any, params: dict[str, Any]
) -> dict[str, Any]:
    """Build Optuna distributions, using labels for equal Python choices.

    Optuna's ``choices.index`` cannot distinguish choices such as ``1``,
    ``True`` and ``1.0``; stored labels keep their parameters distinct.
    """
    distributions: dict[str, Any] = {}
    descriptions = trial.distributions
    for name in params:
        description = descriptions[name]
        choices = description.get("choices")
        if description["kind"] == "categorical" and len(set(choices)) != len(choices):
            labels, params[name] = trial.categorical_labels[name]
            description = {**description, "choices": labels}
        distributions[name] = _optuna_distribution(target, description)
    return distributions


def _trial_template(target: Any, trial: Any, states: dict[str, Any]) -> Any:
    """One atune trial as an Optuna ``FrozenTrial`` template."""
    params = trial.params
    distributions = _trial_distributions(target, trial, params)
    state = states[trial.state]
    values = trial.values
    user_attrs = trial.user_attrs
    if trial.error is not None:
        user_attrs["atune:error"] = trial.error
    if values is not None and any(_math.isnan(value) for value in values):
        state = target.trial.TrialState.FAIL
        values = None
        user_attrs["atune:original_state"] = str(trial.state.value)
        user_attrs["atune:objective_not_finite"] = True
    constraints = trial.constraints
    return target.trial.create_trial(
        state=state,
        values=values,
        params=params,
        distributions=distributions,
        user_attrs=user_attrs,
        system_attrs={} if constraints is None else {"constraints": constraints},
        intermediate_values={
            step: value[0] if isinstance(value, list) else value
            for step, value in trial.intermediates
            if not isinstance(value, list) or value
        },
    )
