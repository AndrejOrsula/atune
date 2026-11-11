"""Facade studies whose engine is a real ``optuna.Study`` (the fallback).

:mod:`._fallback` decides when a study needs Optuna; this module creates and
loads such studies and wraps them in :class:`OptunaStudy`, which converts
facade enums, distributions, frozen trials and exceptions at the boundary.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from types import ModuleType
from typing import Any

from . import _delegate
from ._compat import forward_public, to_optuna
from ._fallback import Reason, optuna_for, translated_errors
from .study import Study, StudyDirection
from .trial import _state


def create_study(
    reason: Reason,
    *,
    storage: Any,
    sampler: Any,
    pruner: Any,
    study_name: str | None,
    direction: Any,
    load_if_exists: bool,
    directions: Sequence[Any] | None,
    seed: int | None,
    atune_options: dict[str, Any],
) -> Any:
    """``optuna.create_study`` for a study that needs Optuna, behind the facade."""
    optuna = optuna_for(reason)
    options = dict(atune_options)
    metric_names = options.pop("metric_names", None)
    _refuse_atune_options(options, reason)
    real_sampler = to_optuna(sampler, optuna)
    if real_sampler is None and seed is not None:
        real_sampler = optuna.samplers.TPESampler(seed=seed)
    with translated_errors():
        real = optuna.create_study(
            storage=to_optuna(storage, optuna),
            sampler=real_sampler,
            pruner=to_optuna(pruner, optuna),
            study_name=study_name,
            direction=to_optuna(direction, optuna),
            load_if_exists=load_if_exists,
            directions=to_optuna(directions, optuna),
        )
        if metric_names is not None:
            real.set_metric_names(list(metric_names))
    return OptunaStudy._of(real)


def load_study(
    reason: Reason,
    *,
    study_name: str | None,
    storage: Any,
    sampler: Any,
    pruner: Any,
    atune_options: dict[str, Any],
) -> Any:
    """``optuna.load_study`` for a study that needs Optuna, behind the facade."""
    optuna = optuna_for(reason)
    _refuse_atune_options(atune_options, reason)
    with translated_errors():
        real = optuna.load_study(
            study_name=study_name,
            storage=to_optuna(storage, optuna),
            sampler=to_optuna(sampler, optuna),
            pruner=to_optuna(pruner, optuna),
        )
    return OptunaStudy._of(real)


def call(reason: Reason, name: str, *args: Any, **kwargs: Any) -> Any:
    """Call ``optuna.<name>`` with converted arguments, for a storage that needs Optuna."""
    optuna = optuna_for(reason)
    with translated_errors():
        return getattr(optuna, name)(
            *(to_optuna(arg, optuna) for arg in args),
            **{key: to_optuna(value, optuna) for key, value in kwargs.items()},
        )


def _refuse_atune_options(options: dict[str, Any], reason: Reason) -> None:
    if options:
        raise NotImplementedError(
            f"atune.optuna: {sorted(options)} configure atune studies, but this study "
            f"runs on Optuna because {reason[0]} is not available on atune; "
            f"{reason[1]}"
        )


def _objective(func: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Wrap ``func`` so the facade's ``TrialPruned`` prunes an Optuna trial."""
    from . import exceptions

    def objective(trial: Any) -> Any:
        try:
            return func(trial)
        except exceptions.TrialPruned as pruned:
            optuna = _delegate.optuna_module("optuna")
            raise optuna.TrialPruned(*pruned.args) from pruned

    return objective


class OptunaStudy(Study):
    """A facade study whose engine is a real ``optuna.Study``.

    Every method takes and returns what Optuna's does, with facade enums,
    distributions, frozen trials and ``TrialPruned`` converted at the
    boundary. Attributes the facade does not define fall through to the
    Optuna study.
    """

    _optuna_study: Any

    @classmethod
    def _of(cls, real: Any) -> OptunaStudy:
        study = cls.__new__(cls)
        study._optuna_study = real
        study.sampler = real.sampler
        study.pruner = real.pruner
        return study

    def __getattr__(self, name: str) -> Any:
        return forward_public(self, "_optuna_study", name)

    def _optuna(self) -> ModuleType:
        return _delegate.optuna_module("optuna")

    # identity and attributes

    @property
    def study_name(self) -> str:
        return self._optuna_study.study_name

    @property
    def _is_multi_objective(self) -> bool:
        return len(self._optuna_study.directions) > 1

    @property
    def directions(self) -> list[Any]:
        return [StudyDirection(int(d)) for d in self._optuna_study.directions]

    @property
    def direction(self) -> Any:
        with translated_errors():
            return StudyDirection(int(self._optuna_study.direction))

    @property
    def metric_names(self) -> list[str] | None:
        return self._optuna_study.metric_names

    def set_metric_names(self, metric_names: list[str]) -> None:
        with translated_errors():
            self._optuna_study.set_metric_names(metric_names)

    @property
    def user_attrs(self) -> dict[str, Any]:
        return self._optuna_study.user_attrs

    def set_user_attr(self, key: str, value: Any) -> None:
        self._optuna_study.set_user_attr(key, value)

    @property
    def system_attrs(self) -> dict[str, Any]:
        return self._optuna_study.system_attrs

    def set_system_attr(self, key: str, value: Any) -> None:
        self._optuna_study.set_system_attr(key, value)

    # trials

    @property
    def trials(self) -> list[Any]:
        return self._optuna_study.trials

    def get_trials(self, deepcopy: bool = True, states: Any = None) -> list[Any]:
        return self._optuna_study.get_trials(
            deepcopy=deepcopy,
            states=None if states is None else tuple(_states(states, self._optuna())),
        )

    @property
    def best_trial(self) -> Any:
        with translated_errors():
            return self._optuna_study.best_trial

    @property
    def best_value(self) -> float:
        with translated_errors():
            return self._optuna_study.best_value

    @property
    def best_params(self) -> dict[str, Any]:
        with translated_errors():
            return self._optuna_study.best_params

    @property
    def best_trials(self) -> list[Any]:
        return self._optuna_study.best_trials

    # running

    def optimize(
        self,
        func: Callable[[Any], Any],
        n_trials: int | None = None,
        timeout: float | None = None,
        n_jobs: int = 1,
        catch: Iterable[type[Exception]] | type[Exception] = (),
        callbacks: Iterable[Callable[[Any, Any], None]] | None = None,
        gc_after_trial: bool = False,
        show_progress_bar: bool = False,
    ) -> None:
        wrapped = None
        if callbacks is not None:
            wrapped = [_callback(self, callback) for callback in callbacks]
        with translated_errors():
            self._optuna_study.optimize(
                _objective(func),
                n_trials=n_trials,
                timeout=timeout,
                n_jobs=n_jobs,
                catch=catch,
                callbacks=wrapped,
                gc_after_trial=gc_after_trial,
                show_progress_bar=show_progress_bar,
            )

    def ask(self, fixed_distributions: dict[str, Any] | None = None) -> Any:
        with translated_errors():
            return self._optuna_study.ask(
                to_optuna(fixed_distributions, self._optuna())
            )

    def tell(
        self,
        trial: Any,
        values: Any = None,
        state: Any = None,
        skip_if_finished: bool = False,
    ) -> Any:
        with translated_errors():
            return self._optuna_study.tell(
                trial,
                values,
                state=to_optuna(_facade_state(state), self._optuna()),
                skip_if_finished=skip_if_finished,
            )

    def stop(self) -> None:
        self._optuna_study.stop()

    def enqueue_trial(
        self,
        params: dict[str, Any],
        user_attrs: dict[str, Any] | None = None,
        skip_if_exists: bool = False,
    ) -> None:
        self._optuna_study.enqueue_trial(
            params, user_attrs=user_attrs, skip_if_exists=skip_if_exists
        )

    def add_trial(self, trial: Any) -> None:
        with translated_errors():
            self._optuna_study.add_trial(to_optuna(trial, self._optuna()))

    def add_trials(self, trials: Iterable[Any]) -> None:
        for trial in trials:
            self.add_trial(trial)

    def trials_dataframe(self, *args: Any, **kwargs: Any) -> Any:
        return self._optuna_study.trials_dataframe(*args, **kwargs)


def _facade_state(state: Any) -> Any:
    return None if state is None else _state(state)


def _states(states: Any, optuna: ModuleType) -> Iterator[Any]:
    for state in states:
        yield optuna.trial.TrialState(int(_state(state)))


def _callback(
    study: OptunaStudy, callback: Callable[[Any, Any], None]
) -> Callable[[Any, Any], None]:
    def call(_real_study: Any, frozen: Any) -> None:
        callback(study, frozen)

    return call
