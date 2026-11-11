"""Optuna's ``optuna.trial`` names over atune's live and frozen trials.

:class:`Trial` wraps the live :class:`atune.Trial` an objective receives and
:class:`FrozenTrial` wraps a recorded :class:`atune.FrozenTrial`; both answer
Optuna's attribute names and types. Attributes they do not define fall
through to the wrapped atune object, so atune-only methods such as
``trial.seed()`` or ``trial.record_checkpoint(...)`` remain reachable.
"""

from __future__ import annotations

import datetime
import enum
import math
import operator
import random
import warnings
from collections.abc import Callable, Container, Sequence
from typing import TYPE_CHECKING, Any

import atune as _atune

from . import _delegate
from . import distributions as _dist
from ._compat import OptunaCompatMeta, forward_public, is_optuna_object

if TYPE_CHECKING:
    from .study import Study

# Optuna's own submodules (``optuna.storages.journal``, ``optuna.samplers.nsgaii``,
# ...) import through this name; see ``atune.optuna._OptunaSubmodules``.
__path__: list[str] = []

__all__ = [
    "BaseTrial",
    "FixedTrial",
    "FrozenTrial",
    "Trial",
    "TrialState",
    "create_trial",
]


class TrialState(enum.IntEnum):
    """Optuna's trial states, with Optuna's integer values.

    The members equal real Optuna's ``TrialState`` members, so states from
    either library compare equal and work in ``states=`` filters. An atune
    ``paused`` trial reads as ``RUNNING``: it is unfinished and can resume, and
    Optuna has no paused state.
    """

    RUNNING = 0
    COMPLETE = 1
    PRUNED = 2
    FAIL = 3
    WAITING = 4

    __str__ = enum.Enum.__str__  # Optuna shows the member name

    def __repr__(self) -> str:
        return f"<TrialState.{self.name}: {self.value}>"

    def is_finished(self) -> bool:
        """Whether the state is terminal (``COMPLETE``, ``PRUNED`` or ``FAIL``)."""
        return self != TrialState.RUNNING and self != TrialState.WAITING


_FROM_LABEL = {
    "waiting": TrialState.WAITING,
    "running": TrialState.RUNNING,
    "paused": TrialState.RUNNING,
    "complete": TrialState.COMPLETE,
    "pruned": TrialState.PRUNED,
    "failed": TrialState.FAIL,
    "fail": TrialState.FAIL,
}

_NATIVE_LABEL = {
    TrialState.WAITING: "waiting",
    TrialState.RUNNING: "running",
    TrialState.COMPLETE: "complete",
    TrialState.PRUNED: "pruned",
    TrialState.FAIL: "failed",
}


def _state(value: Any) -> TrialState:
    """Return the facade state for a facade, atune, real Optuna, label or int state."""
    if isinstance(value, TrialState):
        return value
    if isinstance(value, str):  # atune's str-enum members and plain labels
        label = value.value if isinstance(value, enum.Enum) else value
        mapped = _FROM_LABEL.get(str(label).lower())
        if mapped is not None:
            return mapped
    elif isinstance(value, int) and not isinstance(value, bool):
        try:
            return TrialState(int(value))  # real Optuna's IntEnum members too
        except ValueError:
            pass
    raise ValueError(f"unknown trial state: {value!r}")


def _native_label(state: Any) -> str:
    """Return atune's label for a trial state given in any accepted spelling."""
    return _NATIVE_LABEL[_state(state)]


def _native_states(states: Container[Any] | None) -> list[str] | None:
    """Return atune state labels for an Optuna ``states`` filter."""
    if states is None:
        return None
    labels: list[str] = []
    for state in states:  # type: ignore[attr-defined]
        mapped = _state(state)
        labels.append(_NATIVE_LABEL[mapped])
        if mapped is TrialState.RUNNING:
            labels.append("paused")
    return labels


class BaseTrial(metaclass=OptunaCompatMeta):
    """Base class of the facade's trial types."""


def _check_suggest(trial: Any, name: str, distribution: _dist.BaseDistribution) -> Any:
    """Return a fixed trial's value for ``name`` after Optuna's checks."""
    if name not in trial._params:
        raise ValueError(f"The value of the parameter '{name}' is not found.")
    value = trial._params[name]
    if not distribution._contains(value):
        warnings.warn(
            f"The value {value} of the parameter '{name}' is out of the range "
            f"of the distribution {distribution}.",
            stacklevel=3,
        )
    trial._distributions[name] = distribution
    return value


class _FixedSuggestMixin:
    """``suggest_*`` that return recorded values, as Optuna's fixed trials do."""

    _params: dict[str, Any]
    _distributions: dict[str, _dist.BaseDistribution]

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        step: float | None = None,
        log: bool = False,
    ) -> float:
        return float(
            _check_suggest(self, name, _dist.FloatDistribution(low, high, log, step))
        )

    def suggest_int(
        self, name: str, low: int, high: int, *, step: int = 1, log: bool = False
    ) -> int:
        return int(
            _check_suggest(self, name, _dist.IntDistribution(low, high, log, step))
        )

    def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any:
        return _check_suggest(self, name, _dist.CategoricalDistribution(choices))

    def suggest_uniform(self, name: str, low: float, high: float) -> float:
        return self.suggest_float(name, low, high)

    def suggest_loguniform(self, name: str, low: float, high: float) -> float:
        return self.suggest_float(name, low, high, log=True)

    def suggest_discrete_uniform(
        self, name: str, low: float, high: float, q: float
    ) -> float:
        return self.suggest_float(name, low, high, step=q)

    def report(self, value: float, step: int) -> None:
        """No-op, as on Optuna's fixed and frozen trials."""

    def should_prune(self) -> bool:
        """Always ``False``, as on Optuna's fixed and frozen trials."""
        return False


class FixedTrial(_FixedSuggestMixin, BaseTrial):
    """A trial whose ``suggest_*`` return the given ``params``, for testing objectives."""

    def __init__(self, params: dict[str, Any], number: int = 0) -> None:
        self._params = dict(params)
        self._distributions: dict[str, _dist.BaseDistribution] = {}
        self._user_attrs: dict[str, Any] = {}
        self._constraints: dict[str, float] = {}
        self.number = number
        self.datetime_start = datetime.datetime.now()

    def set_user_attr(self, key: str, value: Any) -> None:
        self._user_attrs[key] = value

    def set_constraint(self, key: str, value: Any) -> None:
        self._constraints[key] = float(value)

    @property
    def constraints(self) -> dict[str, float]:
        return dict(self._constraints)

    @property
    def params(self) -> dict[str, Any]:
        return {name: self._params[name] for name in self._distributions}

    @property
    def distributions(self) -> dict[str, _dist.BaseDistribution]:
        return dict(self._distributions)

    @property
    def user_attrs(self) -> dict[str, Any]:
        return dict(self._user_attrs)

    @property
    def system_attrs(self) -> dict[str, Any]:
        return {}

    @property
    def relative_params(self) -> dict[str, Any]:
        return {}


class Trial(BaseTrial):
    """The live trial an objective receives, with Optuna's methods.

    The difference from atune's own :class:`atune.Trial` is pruning: atune's
    ``report`` raises :class:`atune.Pruned` itself, while Optuna's ``report``
    only records the value and the objective decides with ``should_prune``.
    This wrapper takes Optuna's side. ``report`` records the value and, when
    the pruner stops the trial, remembers the decision for ``should_prune``.
    The pruner's decision stands either way: a pruned trial is recorded
    pruned even when the objective returns a value instead of raising
    ``TrialPruned``.

    An enqueued trial whose categorical value atune cannot store yet (the
    study has not seen that parameter's choices) runs *detached*: the facade
    answers ``suggest_*`` from the enqueued values, draws any other parameter
    uniformly at random, and records the finished trial as history.
    """

    def __init__(
        self,
        study: Study,
        native: _atune.Trial | None,
        handle: Any = None,
        *,
        entry: dict[str, Any] | None = None,
        number: int | None = None,
    ) -> None:
        self.study = study
        self._native = native
        self._handle = handle
        self._number = native.number if native is not None else int(number or 0)
        self._distributions: dict[str, _dist.BaseDistribution] = {}
        self._reports: dict[int, float] = {}
        self._prune_requested = False
        self.datetime_start = datetime.datetime.now()
        self._finished = False
        # Detached state (``native is None``).
        self._entry = dict(entry or {})
        self._values: dict[str, Any] = {}
        self._attrs: dict[str, Any] = {}
        self._constraint_values: dict[str, float] = {}
        self._rng: random.Random | None = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        native = self.__dict__.get("_native")
        if native is None:
            raise AttributeError(
                f"{name!r} is not available on trial {self._number}, which runs an "
                "enqueued configuration outside atune's sampler"
            )
        return getattr(native, name)

    def __repr__(self) -> str:
        return f"Trial(number={self.number})"

    @property
    def number(self) -> int:
        return self._number

    def _local_or_native(self, local: dict[str, Any], attribute: str) -> Any:
        """A copy of ``local`` for a trial run in Python, else the native value."""
        if self._native is None:
            return dict(local)
        return getattr(self._native, attribute)

    @property
    def params(self) -> dict[str, Any]:
        return self._local_or_native(self._values, "params")

    @property
    def distributions(self) -> dict[str, _dist.BaseDistribution]:
        return dict(self._distributions)

    @property
    def user_attrs(self) -> dict[str, Any]:
        return self._local_or_native(self._attrs, "user_attrs")

    @property
    def system_attrs(self) -> dict[str, Any]:
        """Always empty: atune has no system attributes."""
        return {}

    @property
    def relative_params(self) -> dict[str, Any]:
        """Always empty: atune samplers expose no relative parameters."""
        return {}

    @property
    def constraints(self) -> dict[str, float]:
        return self._local_or_native(self._constraint_values, "constraints")

    def set_user_attr(self, key: str, value: Any) -> None:
        if self._native is None:
            self._attrs[key] = value
        else:
            self._native.set_user_attr(key, value)

    def set_constraint(self, key: str, value: Any) -> None:
        if self._native is None:
            self._constraint_values[key] = float(value)
        else:
            self._native.set_constraint(key, value)

    def _close(self) -> None:
        """Keep the finished trial's record readable after atune closes it."""
        native = self._native
        if native is not None:
            self._values = dict(native.params)
            self._attrs = dict(native.user_attrs)
            self._constraint_values = dict(native.constraints)
            self._native = None
        self._finished = True

    def _sample(
        self,
        name: str,
        distribution: _dist.BaseDistribution,
        native_call: Callable[[], Any],
    ) -> Any:
        if self._finished:
            raise RuntimeError(f"Trial {self._number} has already finished.")
        value = (
            native_call()
            if self._native is not None
            else self._detached(name, distribution)
        )
        self._distributions[name] = distribution
        return value

    def _detached(self, name: str, distribution: _dist.BaseDistribution) -> Any:
        if name in self._values:
            return self._values[name]
        if name in self._entry:
            value = self._entry[name]
            if not distribution._contains(value):
                warnings.warn(
                    f"Fixed parameter '{name}' with value {value} is out of range "
                    f"for distribution {distribution}.",
                    stacklevel=4,
                )
        else:
            if self._rng is None:
                self._rng = random.Random(f"{self.study._seed}:{self._number}")
            value = _draw(distribution, self._rng)
        if isinstance(distribution, _dist.FloatDistribution):
            value = float(value)
        elif isinstance(distribution, _dist.IntDistribution):
            value = int(value)
        self._values[name] = value
        return value

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        step: float | None = None,
        log: bool = False,
    ) -> float:
        return self._sample(
            name,
            _dist.FloatDistribution(low, high, log, step),
            lambda: self._native.suggest_float(name, low, high, log=log, step=step),  # type: ignore[union-attr]
        )

    def suggest_int(
        self, name: str, low: int, high: int, *, step: int = 1, log: bool = False
    ) -> int:
        return self._sample(
            name,
            _dist.IntDistribution(low, high, log, step),
            lambda: self._native.suggest_int(name, low, high, log=log, step=step),  # type: ignore[union-attr]
        )

    def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any:
        return self._sample(
            name,
            _dist.CategoricalDistribution(choices),
            lambda: self._native.suggest_categorical(name, choices),  # type: ignore[union-attr]
        )

    def suggest_uniform(self, name: str, low: float, high: float) -> float:
        """Deprecated Optuna spelling of ``suggest_float(name, low, high)``."""
        _deprecated("suggest_uniform", "suggest_float(name, low, high)")
        return self.suggest_float(name, low, high)

    def suggest_loguniform(self, name: str, low: float, high: float) -> float:
        """Deprecated Optuna spelling of ``suggest_float(name, low, high, log=True)``."""
        _deprecated("suggest_loguniform", "suggest_float(name, low, high, log=True)")
        return self.suggest_float(name, low, high, log=True)

    def suggest_discrete_uniform(
        self, name: str, low: float, high: float, q: float
    ) -> float:
        """Deprecated Optuna spelling of ``suggest_float(name, low, high, step=q)``."""
        _deprecated(
            "suggest_discrete_uniform", "suggest_float(name, low, high, step=q)"
        )
        return self.suggest_float(name, low, high, step=q)

    def _suggest(self, name: str, distribution: Any) -> Any:
        description = _dist._to_atune(distribution)
        kind = description["kind"]
        if kind == "float":
            return self.suggest_float(
                name,
                description["low"],
                description["high"],
                step=description["step"],
                log=description["log"],
            )
        if kind == "int":
            return self.suggest_int(
                name,
                description["low"],
                description["high"],
                step=description["step"],
                log=description["log"],
            )
        if kind == "bool":
            return self.suggest_categorical(name, (False, True))
        return self.suggest_categorical(name, description["choices"])

    def report(self, value: float, step: int) -> None:
        """Record ``value`` at ``step``; a prune decision waits for ``should_prune``."""
        if isinstance(step, bool):
            raise TypeError(f"`step` must be an integer, but got {step!r}.")
        step = operator.index(step)
        if step < 0:
            raise ValueError(f"`step` must be non-negative, but got {step}.")
        value = float(value)
        if step in self._reports:
            warnings.warn(
                f"The reported value is ignored because this `step` {step} is "
                "already reported.",
                stacklevel=2,
            )
            return
        self._reports[step] = value
        if self._native is not None:
            self._report_native(value, step)

    def _report_native(self, value: float, step: int) -> None:
        try:
            self._native.report(value, step)  # type: ignore[union-attr]
        except _atune.Pruned:
            self._prune_requested = True

    def should_prune(self) -> bool:
        """Whether the pruner has decided to stop this trial."""
        if self._prune_requested:
            return True
        pruner = self.study._python_pruner
        if pruner is not None:
            snapshot = _PendingTrial(self, None, TrialState.RUNNING)
            return bool(pruner.prune(self.study, snapshot))
        if self._native is None:
            return False
        return self._native.should_prune()


def _draw(distribution: _dist.BaseDistribution, rng: random.Random) -> Any:
    """A uniform draw from ``distribution`` (log-uniform when ``log``)."""
    if isinstance(distribution, _dist.CategoricalDistribution):
        return distribution.choices[rng.randrange(len(distribution.choices))]
    low, high = distribution.low, distribution.high  # type: ignore[attr-defined]
    log = distribution.log  # type: ignore[attr-defined]
    step = distribution.step  # type: ignore[attr-defined]
    if isinstance(distribution, _dist.IntDistribution):
        if log:
            drawn = math.exp(rng.uniform(math.log(low), math.log(high + 1)))
            return min(max(int(drawn), low), high)
        return low + step * rng.randrange((high - low) // step + 1)
    if log:
        return math.exp(rng.uniform(math.log(low), math.log(high)))
    if step is not None:
        return min(low + step * rng.randrange(int((high - low) / step) + 1), high)
    return rng.uniform(low, high)


def _deprecated(old: str, new: str) -> None:
    warnings.warn(
        f"{old} has been deprecated in Optuna; use {new} instead.",
        FutureWarning,
        stacklevel=3,
    )


class FrozenTrial(_FixedSuggestMixin, BaseTrial):
    """A recorded trial with Optuna's attributes.

    Reads go to the wrapped :class:`atune.FrozenTrial`; ``suggest_*`` return the
    recorded parameter, so ``objective(study.best_trial)`` re-runs the best
    configuration as it does under Optuna. ``set_user_attr`` changes this
    snapshot only. Calling the constructor builds terminal history with
    :func:`create_trial`'s rules.
    """

    def __init__(
        self,
        number: int,
        state: TrialState,
        value: float | None,
        datetime_start: datetime.datetime | None,
        datetime_complete: datetime.datetime | None,
        params: dict[str, Any],
        distributions: dict[str, Any],
        user_attrs: dict[str, Any],
        system_attrs: dict[str, Any],
        intermediate_values: dict[int, float],
        trial_id: int,
        *,
        values: Sequence[float] | None = None,
    ) -> None:
        created = create_trial(
            state=state,
            value=value,
            values=values,
            params=params,
            distributions=distributions,
            user_attrs=user_attrs,
            system_attrs=system_attrs,
            intermediate_values=intermediate_values,
        )
        self._init(created._native, number)

    def _init(self, native: Any, number: int | None = None) -> None:
        self._native = native
        self._number = native.number if number is None else number
        self._local_attrs: dict[str, Any] | None = None
        self._distribution_cache: dict[str, _dist.BaseDistribution] | None = None

    @classmethod
    def _wrap(cls, native: Any) -> FrozenTrial:
        trial = cls.__new__(cls)
        trial._init(native)
        return trial

    def __getattr__(self, name: str) -> Any:
        return forward_public(self, "_native", name)

    def __repr__(self) -> str:
        return (
            f"FrozenTrial(number={self.number}, state={self.state!r}, "
            f"values={self.values}, params={self.params})"
        )

    def __eq__(self, other: object) -> bool:
        if not type.__instancecheck__(FrozenTrial, other):
            return NotImplemented
        return self._native == other._native  # type: ignore[attr-defined]

    def __lt__(self, other: FrozenTrial) -> bool:
        return self.number < other.number

    def __le__(self, other: FrozenTrial) -> bool:
        return self.number <= other.number

    def __hash__(self) -> int:
        return hash(self._native)

    @property
    def _params(self) -> dict[str, Any]:  # type: ignore[override]
        return self._native.params

    @property
    def _distributions(self) -> dict[str, _dist.BaseDistribution]:  # type: ignore[override]
        if self._distribution_cache is None:
            self._distribution_cache = {
                name: _dist._from_atune(description)
                for name, description in self._native.distributions.items()
            }
        return self._distribution_cache

    @property
    def number(self) -> int:
        return self._number

    @property
    def trial_id(self) -> int:
        """The trial number; atune has no separate storage identifier."""
        return self._number

    @property
    def state(self) -> TrialState:
        return _state(self._native.state)

    @property
    def value(self) -> float | None:
        values = self.values
        if values is None:
            return None
        if len(values) > 1:
            raise RuntimeError(
                "This attribute is not available during multi-objective optimization."
            )
        return values[0]

    @property
    def values(self) -> list[float] | None:
        return self._native.values

    @property
    def params(self) -> dict[str, Any]:
        return self._native.params

    @property
    def distributions(self) -> dict[str, _dist.BaseDistribution]:
        return dict(self._distributions)

    @property
    def user_attrs(self) -> dict[str, Any]:
        if self._local_attrs is not None:
            return dict(self._local_attrs)
        return self._native.user_attrs

    def set_user_attr(self, key: str, value: Any) -> None:
        if self._local_attrs is None:
            self._local_attrs = self._native.user_attrs
        self._local_attrs[key] = value

    @property
    def system_attrs(self) -> dict[str, Any]:
        """``{"constraints": [...]}`` for a constrained trial, else empty."""
        constraints = self._native.constraints
        return {} if constraints is None else {"constraints": list(constraints)}

    @property
    def constraints(self) -> list[float] | None:
        return self._native.constraints

    @property
    def intermediate_values(self) -> dict[int, float]:
        return {
            step: value[0] if isinstance(value, list) else value
            for step, value in self._native.intermediates
            if not isinstance(value, list) or value
        }

    @property
    def last_step(self) -> int | None:
        return self._native.last_step

    @property
    def datetime_start(self) -> datetime.datetime | None:
        return _local(self._native.datetime_start)

    @property
    def datetime_complete(self) -> datetime.datetime | None:
        return _local(self._native.datetime_complete)

    @property
    def duration(self) -> datetime.timedelta | None:
        return self._native.duration


def _local(moment: datetime.datetime | None) -> datetime.datetime | None:
    """Return atune's aware UTC time as the naive local time Optuna reports."""
    return None if moment is None else moment.astimezone().replace(tzinfo=None)


def _created_constraints(
    system_attrs: dict[str, Any] | None, constraints: dict[str, float] | None
) -> dict[str, float] | None:
    """``create_trial``'s constraints, from either keyword; warn about the rest.

    Optuna's ``system_attrs["constraints"]`` list becomes named constraints
    ``"0"``, ``"1"``, ...; other system attributes have no atune home.
    """
    system_attrs = dict(system_attrs or {})
    listed = system_attrs.pop("constraints", None)
    if system_attrs:
        warnings.warn(
            f"atune.optuna: atune has no system attributes; {sorted(system_attrs)} "
            "are not recorded. Use user_attrs instead.",
            UserWarning,
            stacklevel=3,
        )
    if listed is None:
        return constraints
    if constraints is not None:
        raise ValueError("pass constraints or system_attrs['constraints'], not both")
    return {str(index): float(item) for index, item in enumerate(listed)}


def _check_not_nan(value: float | None, values: Sequence[float] | None) -> None:
    """Refuse a NaN trial value, as Optuna's ``create_trial`` does."""
    if value is not None and math.isnan(value):
        raise ValueError("a trial value must not be NaN")
    if values is not None and any(math.isnan(item) for item in values):
        raise ValueError("a trial value must not be NaN")


def create_trial(
    *,
    state: TrialState = TrialState.COMPLETE,
    value: float | None = None,
    values: Sequence[float] | None = None,
    params: dict[str, Any] | None = None,
    distributions: dict[str, Any] | None = None,
    user_attrs: dict[str, Any] | None = None,
    system_attrs: dict[str, Any] | None = None,
    intermediate_values: dict[int, float] | None = None,
    constraints: dict[str, float] | None = None,
) -> FrozenTrial:
    """Build terminal history for ``Study.add_trial`` without running an objective.

    ``system_attrs`` may carry only Optuna's ``"constraints"`` list, which
    becomes named constraints ``"0"``, ``"1"``, ...; atune has no other system
    attributes. Only ``COMPLETE``, ``PRUNED`` and ``FAIL`` are supported. A
    pruned trial's value comes from its last intermediate value.
    """
    constraints = _created_constraints(system_attrs, constraints)
    mapped = _state(state)
    _check_not_nan(value, values)
    if mapped is not TrialState.COMPLETE:
        # Optuna lets terminal non-complete trials carry values; atune derives a
        # pruned value from the last intermediate and records none on failure.
        value = values = None
    native = _atune.create_trial(
        state=_NATIVE_LABEL[mapped],
        value=value,
        values=None if values is None else list(values),
        params=params,
        distributions=(
            None
            if distributions is None
            else {name: _dist._to_atune(item) for name, item in distributions.items()}
        ),
        user_attrs=user_attrs,
        intermediate_values=intermediate_values,
        constraints=constraints,
    )
    return FrozenTrial._wrap(native)


def _native_frozen(trial: Any) -> Any:
    """Return atune terminal history for a facade, atune or real Optuna frozen trial.

    A real Optuna trial (for example from an Optuna study's ``trials``) is
    converted; Optuna's internal system attributes other than constraints are
    not copied.
    """
    if type.__instancecheck__(FrozenTrial, trial):
        return trial._native
    if isinstance(trial, _atune.FrozenTrial):
        return trial
    if is_optuna_object(trial, "FrozenTrial"):
        constraints = trial.system_attrs.get("constraints")
        return create_trial(
            state=trial.state,
            values=trial.values,
            params=trial.params,
            distributions=trial.distributions,
            user_attrs=trial.user_attrs,
            intermediate_values=trial.intermediate_values,
            constraints=(
                None
                if constraints is None
                else {str(i): float(v) for i, v in enumerate(constraints)}
            ),
        )._native
    raise TypeError(
        f"expected a FrozenTrial (from create_trial or a study), got {trial!r}"
    )


class _PendingTrial:
    """A frozen-trial snapshot of a live trial.

    What a Python pruner's ``prune`` and a ``constraints_func`` see: Optuna's
    ``FrozenTrial`` attributes for a trial that is running or about to be told.
    """

    def __init__(
        self, trial: Trial, values: list[float] | None, state: TrialState
    ) -> None:
        self.number = trial.number
        self.trial_id = trial.number
        self.params = trial.params
        self.distributions = trial.distributions
        self.user_attrs = trial.user_attrs
        self.system_attrs: dict[str, Any] = {}
        self.values = values
        self.value = None if values is None or len(values) != 1 else values[0]
        self.state = state
        self.datetime_start = trial.datetime_start
        self.datetime_complete = None
        self.duration = None
        self.intermediate_values = dict(sorted(trial._reports.items()))
        self.last_step = max(trial._reports) if trial._reports else None


def _apply_constraints(
    constraints_func: Callable[[Any], Sequence[float]] | None,
    trial: Trial,
    values: list[float] | None,
    state: TrialState,
) -> None:
    """Record ``constraints_func``'s vector on the live trial, as Optuna's samplers do."""
    if constraints_func is None:
        return
    vector = constraints_func(_PendingTrial(trial, values, state))
    for index, item in enumerate(vector):
        trial.set_constraint(str(index), float(item))


__getattr__ = _delegate.forwarder("optuna.trial")
