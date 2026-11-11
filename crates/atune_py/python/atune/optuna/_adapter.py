"""Copy atune history into an in-memory Optuna study for read-only tools.

Install ``atune[optuna]`` to use this adapter. Importing this module does not
load Optuna; only :func:`to_optuna_study` needs the optional dependency.

The package ``atune.optuna`` re-exports :func:`to_optuna_study` beside its
Optuna-compatible facade. This file stays self-contained, because the
stub generator loads it alone as ``atune.optuna`` to validate the export.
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
    """Return an independent snapshot suitable for Optuna's reading interface.

    The copy uses ``InMemoryStorage``. atune storage remains the source of
    truth; changing or optimizing the copy never writes back. Stop concurrent
    writers before copying if study attributes and trials must describe one
    instant. Reading a live study does not lock its writers.

    Matches the journal/RDB converters: paused trials become RUNNING,
    categorical choices and parameters keep their bool, int, float or str
    type (a choice set with two values Python counts as equal uses its stored
    string labels instead), boolean distributions stay boolean categoricals, constraints use the
    ``constraints`` system attribute, and multi-objective intermediate reports
    retain objective zero. Per-trial ranges, trial numbers, objective values,
    directions and JSON user attributes are preserved. A NaN objective becomes
    FAIL with the RDB converter's degradation attributes.

    Optuna assigns fresh timestamps. Worker, retry, checkpoint, lineage and
    per-seed payloads are outside this Python reading snapshot. Wide integer
    parameters share Optuna's float representation limitation above 2**53.
    This adapter promises no Optuna optimization or storage interoperability.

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
    """The trial's Optuna distributions; ``params`` switch to labels where needed.

    Typed payloads, as the converters write them, unless two choices
    compare equal in Python (`1`, `True`, `1.0`), where Optuna's
    `choices.index` would confuse them: then labels.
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
