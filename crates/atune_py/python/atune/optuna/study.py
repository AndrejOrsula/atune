"""Optuna's ``optuna.study`` API over an atune study.

:class:`Study` wraps :class:`atune.Study` and answers Optuna's names, types
and errors: ``best_trial`` raises ``ValueError`` before a trial completes,
``direction`` returns :class:`StudyDirection`, trials are
:class:`~atune.optuna.trial.FrozenTrial` objects, ``optimize`` hands the
objective an Optuna-style :class:`~atune.optuna.trial.Trial`. Attributes it does
not define fall through to the wrapped atune study, so atune-only methods
such as ``study.param_importance()`` remain reachable.

Where Optuna's behavior needs more than one atune call, the study does the
bookkeeping itself:

* Several asked trials may be open at once. An in-memory study moves to a
  private temporary SQLite file the first time a second trial is asked, and
  each open trial gets its own handle on that file.
* Joint samplers (CMA-ES, GP, NSGA) on an in-memory study learn their search
  space from the first completed trial, as Optuna's do, and the ``"auto"``
  resources of the successive-halving and Hyperband pruners are estimated from
  it. The study is then rebuilt with the same history and seed.
* An enqueued categorical value atune cannot store yet runs as a detached
  trial (see :class:`~atune.optuna.trial.Trial`).

A study whose configuration needs a feature atune lacks runs on real Optuna
instead, behind this same interface (see :func:`atune.optuna.set_fallback`).
"""

from __future__ import annotations

import datetime
import enum
import gc
import math
import os
import secrets
import shutil
import tempfile
import time
import uuid
import warnings
import weakref
import zlib
from collections.abc import Callable, Container, Iterable, Sequence
from typing import Any

import atune as _atune

from . import _delegate, _fallback
from . import distributions as _dist
from . import pruners as _pruners
from . import samplers as _samplers
from . import storages as _storages
from ._compat import OptunaCompatMeta, forward_public
from .exceptions import DuplicatedStudyError
from .trial import (
    FrozenTrial,
    Trial,
    TrialState,
    _apply_constraints,
    _native_frozen,
    _native_label,
    _native_states,
    _state,
)

# Optuna's own submodules (``optuna.storages.journal``, ``optuna.samplers.nsgaii``,
# ...) import through this name; see ``atune.optuna._OptunaSubmodules``.
__path__: list[str] = []

__all__ = [
    "MaxTrialsCallback",
    "Study",
    "StudyDirection",
    "StudySummary",
    "copy_study",
    "create_study",
    "delete_study",
    "get_all_study_names",
    "get_all_study_summaries",
    "load_study",
]

ObjectiveFuncType = Callable[[Trial], "float | Sequence[float]"]


class StudyDirection(enum.IntEnum):
    """Optuna's study directions, with Optuna's integer values.

    The members equal real Optuna's ``StudyDirection`` members.
    """

    NOT_SET = 0
    MINIMIZE = 1
    MAXIMIZE = 2


def _direction_label(direction: Any) -> str:
    """Return ``"minimize"``/``"maximize"`` for a direction in any spelling."""
    if isinstance(direction, enum.Enum) and isinstance(direction.value, str):
        label = direction.value  # atune's str-enum
    elif isinstance(direction, str):
        label = direction.lower()
    elif isinstance(direction, int) and not isinstance(direction, bool):
        label = {1: "minimize", 2: "maximize"}.get(int(direction), str(direction))
    else:
        label = str(getattr(direction, "name", direction)).lower()
    if label not in ("minimize", "maximize"):
        raise ValueError(
            f"Please set either 'minimize' or 'maximize' to direction. You specified {direction!r}."
        )
    return label


def _directions(direction: Any, directions: Sequence[Any] | None) -> list[str]:
    if direction is not None and directions is not None:
        raise ValueError("Specify only one of `direction` and `directions`.")
    if directions is not None:
        if isinstance(directions, str) or len(directions) == 0:
            raise ValueError("`directions` must be a non-empty sequence of directions.")
        return [_direction_label(item) for item in directions]
    return [_direction_label("minimize" if direction is None else direction)]


class _InvalidObjectiveValue(Exception):
    """An objective result Optuna records as ``FAIL`` rather than raising."""


def _float_values(result: Any) -> list[float] | None:
    """Return ``result`` as floats, or ``None`` when Optuna would not accept it.

    Like Optuna: a sequence is one value per objective, anything else is one
    value converted with ``float`` (so NumPy scalars and 0-d arrays work).
    """
    if result is None or isinstance(result, (str, bytes)):
        return None
    try:
        if isinstance(result, Sequence):
            return [float(item) for item in result]
        return [float(result)]
    except (TypeError, ValueError):
        return None


def _checked_values(result: Any, n_objectives: int) -> list[float]:
    """The objective's values, or :class:`_InvalidObjectiveValue` saying why not."""
    values = _float_values(result)
    if values is None:
        raise _InvalidObjectiveValue(
            f"The objective returned {result!r}, which is not a float or a "
            "sequence of floats."
        )
    if len(values) != n_objectives:
        raise _InvalidObjectiveValue(
            f"The objective returned {len(values)} values for {n_objectives} directions."
        )
    if any(math.isnan(value) for value in values):
        raise _InvalidObjectiveValue(f"The objective returned NaN: {result!r}.")
    return values


def _is_facade(value: Any, klass: type) -> bool:
    """``isinstance`` without the metaclass's real-Optuna mirroring."""
    return type.__instancecheck__(klass, value)


def _resolve_seed(seed: int | None, sampler: Any) -> int:
    sampler_seed = sampler._seed if _is_facade(sampler, _samplers.BaseSampler) else None
    if seed is not None and sampler_seed is not None and seed != sampler_seed:
        raise ValueError(
            f"create_study(seed={seed}) and the sampler's seed={sampler_seed} disagree; "
            "atune derives every seed from one study seed"
        )
    if seed is not None:
        return seed
    if sampler_seed is not None:
        return sampler_seed
    # An unseeded Optuna study is nondeterministic; atune records this seed.
    return secrets.randbits(64)


def _search_space(search_space: dict[str, Any] | None) -> dict[str, Any] | None:
    if search_space is None:
        return None
    return {name: _dist._to_atune(item) for name, item in search_space.items()}


def _is_joint(sampler: Any) -> bool:
    return _is_facade(sampler, _samplers.BaseSampler) and sampler._joint


_TERMINAL = ("complete", "pruned", "failed")


def _label(state: Any) -> str:
    return str(getattr(state, "value", state)).lower()


# Study attribute holding metric names set after creation (see ``set_metric_names``).
_METRIC_NAMES = "optuna:metric_names"


class Study(metaclass=OptunaCompatMeta):
    """An atune study with Optuna's interface.

    Constructing ``Study(study_name, storage)`` loads the study, as
    :func:`load_study` does.
    """

    _atune_study: Any

    def __init__(
        self,
        study_name: str | None,
        storage: Any,
        sampler: Any = None,
        pruner: Any = None,
    ) -> None:
        loaded = load_study(
            study_name=study_name, storage=storage, sampler=sampler, pruner=pruner
        )
        self.__class__ = type(loaded)
        self.__dict__.update(loaded.__dict__)

    @classmethod
    def _wrap(
        cls,
        native: Any,
        sampler: Any,
        pruner: Any,
        spec: str,
        config: dict[str, Any] | None,
        seed: int | None,
    ) -> Study:
        study = cls.__new__(cls)
        study._atune_study = native
        study.sampler = sampler
        study.pruner = pruner
        study._spec = spec
        study._config = config  # create_study arguments, for rebuilding
        study._seed = (
            seed if seed is not None else zlib.crc32(native.name.encode("utf-8"))
        )
        study._python_pruner = _pruners._python_pruner(pruner)
        study._pruner_pending = _is_facade(
            pruner, _pruners.BasePruner
        ) and not pruner._resolve(())
        study._space_pending = False
        study._live: dict[int, Trial] = {}  # open asked trials by number
        study._pool: list[Any] = []  # free extra handles on a file storage
        study._queue: list[tuple[dict[str, Any], dict[str, Any]]] = []
        study._native_queue: list[tuple[dict[str, Any], dict[str, Any]]] = []
        study._enqueued: list[dict[str, Any]] = []
        study._stop_requested = False
        study._private_file = False  # the spec is a temporary file this study owns
        return study

    def __getattr__(self, name: str) -> Any:
        return forward_public(self, "_atune_study", name)

    def __repr__(self) -> str:
        return f"Study(study_name={self.study_name!r}, directions={self.directions})"

    # -- identity -------------------------------------------------------------

    @property
    def study_name(self) -> str:
        return self._atune_study.name

    @property
    def _is_multi_objective(self) -> bool:
        return len(self._atune_study.directions) > 1

    @property
    def direction(self) -> StudyDirection:
        if self._is_multi_objective:
            raise RuntimeError(
                "A single direction cannot be retrieved from a multi-objective study. "
                "Consider using Study.directions to retrieve a list containing all directions."
            )
        return self.directions[0]

    @property
    def directions(self) -> list[StudyDirection]:
        return [
            StudyDirection[_direction_label(d).upper()]
            for d in self._atune_study.directions
        ]

    @property
    def metric_names(self) -> list[str] | None:
        named = self._atune_study.user_attrs.get(_METRIC_NAMES)
        return list(named) if named is not None else self._atune_study.metric_names

    def set_metric_names(self, metric_names: list[str]) -> None:
        """Name the objectives.

        atune records metric names when a study is created, so an in-memory
        study is rebuilt with the names (and its history). Any other study
        keeps them in the reserved study attribute ``optuna:metric_names``, as
        Optuna keeps them in a system attribute; the facade hides that key
        from :attr:`user_attrs`.
        """
        names = list(metric_names)
        if len(names) != len(self._atune_study.directions):
            raise ValueError(
                "The number of objectives must match the length of the metric names."
            )
        if self.metric_names == names:
            return
        stored = self._spec != ":memory:" and not self._private_file
        if self._config is None or stored or self._live:
            self._atune_study.set_user_attr(_METRIC_NAMES, names)
            return
        self._rebuild(metric_names=names)

    # -- attributes -----------------------------------------------------------

    @property
    def user_attrs(self) -> dict[str, Any]:
        attrs = self._atune_study.user_attrs
        attrs.pop(_METRIC_NAMES, None)
        return attrs

    def set_user_attr(self, key: str, value: Any) -> None:
        self._atune_study.set_user_attr(key, value)

    @property
    def system_attrs(self) -> dict[str, Any]:
        """Always empty: atune has no system attributes."""
        return {}

    def set_system_attr(self, key: str, value: Any) -> None:
        """Recorded as the user attribute ``key``; atune has no system attributes."""
        warnings.warn(
            "atune.optuna: atune has no system attributes; set_system_attr records "
            f"{key!r} as a user attribute",
            UserWarning,
            stacklevel=2,
        )
        self._atune_study.set_user_attr(key, value)

    # -- trials ---------------------------------------------------------------

    @property
    def trials(self) -> list[FrozenTrial]:
        return [FrozenTrial._wrap(t) for t in self._atune_study.trials]

    def get_trials(
        self, deepcopy: bool = True, states: Container[TrialState] | None = None
    ) -> list[FrozenTrial]:
        """Trials in ``states`` (all when ``None``); every trial is already a snapshot."""
        native = self._atune_study.get_trials(states=_native_states(states))
        return [FrozenTrial._wrap(t) for t in native]

    def _single_best(self) -> FrozenTrial:
        if self._is_multi_objective:
            raise RuntimeError(
                "A single best trial cannot be retrieved from a multi-objective study. "
                "Consider using Study.best_trials to retrieve a list containing the best trials."
            )
        best = self._atune_study.best_trial
        if best is None:
            raise ValueError("No trials are completed yet.")
        return FrozenTrial._wrap(best)

    @property
    def best_trial(self) -> FrozenTrial:
        return self._single_best()

    @property
    def best_value(self) -> float:
        value = self._single_best().value
        assert value is not None
        return value

    @property
    def best_params(self) -> dict[str, Any]:
        return self._single_best().params

    @property
    def best_trials(self) -> list[FrozenTrial]:
        return [FrozenTrial._wrap(t) for t in self._atune_study.best_trials]

    def _frozen(self, number: int) -> FrozenTrial:
        return FrozenTrial._wrap(self._atune_study.trials[number])

    # -- building and rebuilding ----------------------------------------------

    @property
    def _constraints_func(self) -> Callable[[Any], Sequence[float]] | None:
        return getattr(self.sampler, "_constraints_func", None)

    def _fresh_sampler(self) -> Any:
        return _samplers._build(
            self.sampler, len(self._atune_study.directions), self._seed
        )

    def _fresh_scheduler(self) -> Any:
        return _pruners._build(self.pruner)

    def _rebuild(self, *, to_file: bool = False, **changes: Any) -> None:
        """Replace the native study by one with ``changes``, keeping its history.

        An in-memory study is re-created (in a private temporary SQLite file
        when ``to_file``) with the same seed and configuration, the finished
        trials are added back in order, open trials are replayed, and queued
        configurations are queued again. A file study is reopened with fresh
        sampler and scheduler handles.
        """
        if self._private_file and (to_file or changes):
            to_file = True
        elif self._spec != ":memory:" and not to_file:
            self._reopen_stored(changes)
            return
        assert self._config is not None
        config = {**self._config, **changes}
        spec = self._private_spec() if to_file else ":memory:"
        new = _atune.create_study(
            storage=spec,
            sampler=self._fresh_sampler(),
            scheduler=self._fresh_scheduler(),
            **config,
        )
        self._carry_over(self._atune_study, new)
        self._atune_study = new
        self._config = config
        self._spec = spec
        self._private_file = to_file
        self._pool.clear()

    def _reopen_stored(self, changes: dict[str, Any]) -> None:
        """Reopen a file study with fresh sampler and scheduler handles."""
        if "search_space" in changes or "metric_names" in changes:
            raise RuntimeError("a stored study's configuration cannot change")
        self._atune_study = _atune.load_study(
            self._spec,
            sampler=self._fresh_sampler(),
            scheduler=self._fresh_scheduler(),
        )
        self._pool.clear()

    def _private_spec(self) -> str:
        """A private temporary SQLite file, removed with this study."""
        directory = tempfile.mkdtemp(prefix="atune-optuna-")
        weakref.finalize(self, shutil.rmtree, directory, True)
        return os.path.join(directory, "study.db")

    def _carry_over(self, old: Any, new: Any) -> None:
        """Copy attributes, history, open trials and the queue from ``old`` to ``new``."""
        for key, value in old.user_attrs.items():
            new.set_user_attr(key, value)
        open_numbers = {n for n, t in self._live.items() if t._native is not None}
        history = [t for t in old.trials if t.number not in open_numbers]
        _check_rebuildable(history)
        new.add_trials(history)
        for number in sorted(open_numbers):
            self._replay(self._live[number], new)
        for params, _ in self._native_queue:
            new.enqueue(params)

    def _replay(self, trial: Trial, new: Any) -> None:
        """Re-open the live ``trial`` in ``new``, with its values and reports."""
        old = trial._native
        params = old.params
        try:
            if params:
                new.enqueue(params)
        except _atune.AtuneError as error:
            raise RuntimeError(
                f"atune.optuna: trial {trial.number} is still open and suggested a "
                "categorical parameter no finished trial has used, so atune cannot "
                "open a second trial next to it. Tell it first, or create the study "
                "with storage='sqlite:///study.db'."
            ) from error
        replayed = new.ask()
        if replayed.number != trial.number:
            raise RuntimeError(
                f"atune.optuna: replaying trial {trial.number} gave number {replayed.number}"
            )
        trial._native = replayed
        trial._handle = new
        distributions = dict(trial._distributions)
        trial._distributions.clear()
        for name, distribution in distributions.items():
            if trial._suggest(name, distribution) != params[name]:
                raise RuntimeError(
                    f"atune.optuna: replaying {name!r} changed its value"
                )
        for step, value in trial._reports.items():
            trial._report_native(value, step)
        for key, value in old.user_attrs.items():
            replayed.set_user_attr(key, value)
        for key, value in old.constraints.items():
            replayed.set_constraint(key, value)

    def _settle(self) -> None:
        """After a trial finishes: queue what atune can store, resolve pending settings."""
        self._flush_queue()
        if self._live or not (self._pruner_pending or self._space_pending):
            return
        changes = self._pending_changes()
        if changes is not None:
            self._rebuild(**changes)

    def _flush_queue(self) -> None:
        """Hand queued configurations to atune, in order, while it accepts them."""
        while self._queue and not self._native_queue:
            params, attrs = self._queue[0]
            try:
                self._atune_study.enqueue(params)
            except _atune.AtuneError:
                break
            self._native_queue.append(self._queue.pop(0))

    def _pending_changes(self) -> dict[str, Any] | None:
        """Resolve pending settings; the rebuild changes, or ``None`` for none."""
        changes: dict[str, Any] = {}
        resolved = False
        trials = self._atune_study.trials
        if self._pruner_pending and self.pruner._resolve(trials):
            self._pruner_pending = False
            resolved = True
        if self._space_pending:
            complete = [t for t in trials if _label(t.state) == "complete"]
            if complete:
                self._space_pending = False
                changes["search_space"] = dict(complete[0].distributions)
        return changes if resolved or changes else None

    @property
    def _pending(self) -> bool:
        return self._pruner_pending or self._space_pending

    @property
    def _next_detached(self) -> bool:
        """Whether the next trial runs detached.

        It does for a queued configuration atune cannot store yet, and while
        any detached trial is open, so that trial numbers stay in order.
        """
        return bool(self._queue and not self._native_queue) or any(
            t._native is None for t in self._live.values()
        )

    # -- running --------------------------------------------------------------

    def _start(self, native: Any, handle: Any) -> Trial:
        """The facade trial for a native trial that just started."""
        trial = Trial(self, native, handle)
        if self._native_queue:
            _, attrs = self._native_queue.pop(0)
            for key, value in attrs.items():
                native.set_user_attr(key, value)
        return trial

    def optimize(
        self,
        func: ObjectiveFuncType,
        n_trials: int | None = None,
        timeout: float | None = None,
        n_jobs: int = 1,
        catch: Iterable[type[Exception]] | type[Exception] = (),
        callbacks: Iterable[Callable[[Study, FrozenTrial], None]] | None = None,
        gc_after_trial: bool = False,
        show_progress_bar: bool = False,
    ) -> None:
        """Run ``func`` for ``n_trials`` trials or until ``timeout`` seconds pass.

        An exception outside ``catch`` stops the study after the failing trial
        (recorded ``FAIL``) and propagates, as Optuna's does; with
        ``n_jobs > 1`` the trials already running finish first, and the
        remaining ones still run. ``n_jobs=-1`` uses every CPU. ``callbacks``
        and the progress bar run the study with one worker.
        """
        caught = _caught(catch)
        callbacks = list(callbacks or [])
        n_jobs = _workers(n_jobs, bool(callbacks) or show_progress_bar)
        progress = _Progress(show_progress_bar, n_trials, timeout)
        if progress.callback is not None:
            callbacks.append(progress.callback)
        deadline = None if timeout is None else time.monotonic() + timeout
        self._stop_requested = False
        try:
            self._run_rounds(
                func, n_trials, deadline, n_jobs, caught, callbacks, gc_after_trial
            )
        finally:
            progress.close()
            self._settle()

    def _run_rounds(
        self,
        func: ObjectiveFuncType,
        n_trials: int | None,
        deadline: float | None,
        n_jobs: int,
        caught: tuple[type[BaseException], ...],
        callbacks: list[Callable[[Study, FrozenTrial], None]],
        gc_after_trial: bool,
    ) -> None:
        """Run rounds until the trials, the time, or the study's wish run out."""
        remaining = n_trials
        while remaining is None or remaining > 0:
            budget = None if deadline is None else deadline - time.monotonic()
            if budget is not None and budget <= 0:
                return
            ran, more = self._run_round(
                func, remaining, budget, n_jobs, caught, callbacks, gc_after_trial
            )
            if remaining is not None:
                remaining -= ran
            if not more:
                return

    def _run_round(
        self,
        func: ObjectiveFuncType,
        remaining: int | None,
        budget: float | None,
        n_jobs: int,
        caught: tuple[type[BaseException], ...],
        callbacks: list[Callable[[Study, FrozenTrial], None]],
        gc_after_trial: bool,
    ) -> tuple[int, bool]:
        """Run one round; return the trials it ran and whether to run another.

        One trial at a time while the study may still change: a queued
        configuration atune cannot store yet, or a setting the first finished
        trial decides. Otherwise one native run does the rest.
        """
        self._settle()
        segmented = self._pending or bool(self._queue)
        if self._next_detached:
            self._run_detached(func, caught, callbacks, gc_after_trial)
            return 1, not self._stop_requested
        ran = self._run_native(
            func,
            1 if segmented else remaining,
            budget,
            n_jobs,
            caught,
            callbacks,
            gc_after_trial,
        )
        return ran, bool(segmented) and ran > 0 and not self._stop_requested

    def _run_native(
        self,
        func: ObjectiveFuncType,
        n_trials: int | None,
        budget: float | None,
        n_jobs: int,
        caught: tuple[type[BaseException], ...],
        callbacks: list[Callable[[Study, FrozenTrial], None]],
        gc_after_trial: bool,
    ) -> int:
        """One native ``optimize`` call; returns how many trials it started."""
        native = self._atune_study
        fail_fast = n_jobs == 1
        constraints_func = self._constraints_func
        n_objectives = len(native.directions)
        started = 0

        def objective(native_trial: Any) -> Any:
            nonlocal started
            started += 1
            trial = self._start(native_trial, native)
            try:
                return evaluate(trial)
            finally:
                trial._close()

        def evaluate(trial: Trial) -> Any:
            try:
                result = func(trial)
            except (_atune.Pruned, _atune.Paused):
                raise
            except caught:
                raise
            except BaseException as error:
                if _fallback.is_pruned_error(error):
                    raise _atune.Pruned(str(error)) from error
                if fail_fast:
                    native.stop()
                raise
            finally:
                trial._finished = True
                if gc_after_trial:
                    gc.collect()
            values = _checked_values(result, n_objectives)
            _apply_constraints(constraints_func, trial, values, TrialState.COMPLETE)
            return values[0] if n_objectives == 1 else values

        native_callbacks = [self._callback(callback) for callback in callbacks] or None
        native.optimize(
            objective,
            n_trials,
            budget,
            n_jobs,
            caught + (_InvalidObjectiveValue,),
            native_callbacks,
        )
        return started

    def _run_detached(
        self,
        func: ObjectiveFuncType,
        caught: tuple[type[BaseException], ...],
        callbacks: list[Callable[[Study, FrozenTrial], None]],
        gc_after_trial: bool,
    ) -> None:
        """Run one detached trial (an enqueued configuration atune cannot store yet)."""
        trial = self._ask_detached()
        n_objectives = len(self._atune_study.directions)
        error: BaseException | None = None
        values: list[float] | None = None
        try:
            values = _checked_values(func(trial), n_objectives)
            state = TrialState.COMPLETE
        except BaseException as raised:
            if _fallback.is_pruned_error(raised):
                state = TrialState.PRUNED
            else:
                state = TrialState.FAIL
                if not isinstance(raised, caught + (_InvalidObjectiveValue,)):
                    error = raised
                else:
                    warnings.warn(
                        f"Trial {trial.number} failed because of the following error: "
                        f"{raised!r}",
                        UserWarning,
                        stacklevel=3,
                    )
        finally:
            if gc_after_trial:
                gc.collect()
        if state is TrialState.COMPLETE:
            _apply_constraints(self._constraints_func, trial, values, state)
        frozen = self._finish_detached(trial, state, values)
        if error is not None:
            raise error
        for callback in callbacks:
            callback(self, frozen)

    def _callback(
        self, callback: Callable[[Study, FrozenTrial], None]
    ) -> Callable[[Any, Any], None]:
        native = self._atune_study

        def call(_native_study: Any, frozen: Any) -> None:
            try:
                callback(self, FrozenTrial._wrap(frozen))
            except BaseException:
                native.stop()
                raise

        return call

    def ask(self, fixed_distributions: dict[str, Any] | None = None) -> Trial:
        """Start a trial; ``fixed_distributions`` are suggested immediately.

        Any number of asked trials may be open; see the module documentation
        for how an in-memory study makes room for the second one.
        """
        self._settle()
        if self._next_detached:
            trial = self._ask_detached()
        else:
            handle = self._free_handle()
            trial = self._start(handle.ask(), handle)
            self._live[trial.number] = trial
        for name, distribution in (fixed_distributions or {}).items():
            trial._suggest(name, distribution)
        return trial

    def _free_handle(self) -> Any:
        """A native handle with no open trial, making one if needed."""
        busy = {id(t._handle) for t in self._live.values() if t._native is not None}
        if id(self._atune_study) not in busy:
            return self._atune_study
        if self._spec == ":memory:":
            if self._config is None:
                raise RuntimeError(
                    "atune.optuna: this study cannot open a second trial"
                )
            self._rebuild(to_file=True)
            busy = {id(t._handle) for t in self._live.values() if t._native is not None}
        for handle in self._pool:
            if id(handle) not in busy:
                return handle
        handle = _atune.load_study(
            self._spec, sampler=self._fresh_sampler(), scheduler=self._fresh_scheduler()
        )
        self._pool.append(handle)
        return handle

    def _ask_detached(self) -> Trial:
        params, attrs = (
            self._queue.pop(0) if self._queue and not self._native_queue else ({}, {})
        )
        number = len(self._atune_study.trials) + sum(
            1 for t in self._live.values() if t._native is None
        )
        trial = Trial(self, None, entry=params, number=number)
        for key, value in attrs.items():
            trial.set_user_attr(key, value)
        self._live[number] = trial
        return trial

    def _finish_detached(
        self, trial: Trial, state: TrialState, values: list[float] | None
    ) -> FrozenTrial:
        """Record a detached trial as history and return its record."""
        names = list(trial._distributions)
        created = _atune.create_trial(
            state=_native_label(state),
            values=values if state is TrialState.COMPLETE else None,
            params={name: trial._values[name] for name in names},
            distributions={
                name: _dist._to_atune(trial._distributions[name]) for name in names
            },
            user_attrs=trial._attrs or None,
            intermediate_values=dict(trial._reports) or None,
            constraints=trial._constraint_values or None,
        )
        self._atune_study.add_trial(created)
        trial._finished = True
        self._live.pop(trial.number, None)
        # Detached trials told out of order take the numbers they are recorded under.
        number = len(self._atune_study.trials) - 1
        trial._number = number
        detached = sorted(
            (t for t in self._live.values() if t._native is None),
            key=lambda t: t._number,
        )
        for index, other in enumerate(detached):
            del self._live[other._number]
            other._number = number + 1 + index
        self._live.update({t._number: t for t in detached})
        self._settle()
        return self._frozen(number)

    def tell(
        self,
        trial: Trial | int,
        values: float | Sequence[float] | None = None,
        state: TrialState | None = None,
        skip_if_finished: bool = False,
    ) -> FrozenTrial:
        """Finish an asked trial and return its record, with Optuna's state rules.

        ``state=None`` means ``COMPLETE`` with ``values``, or ``FAIL`` without
        them. A ``COMPLETE`` trial whose values are NaN, unconvertible or of
        the wrong count is recorded ``FAIL``, as Optuna records it.
        """
        live = self._open_trial(trial)
        if live is None or live._finished:
            return self._tell_finished(trial, live, skip_if_finished)
        mapped, floats = _told_outcome(
            state, values, len(self._atune_study.directions), live.number
        )
        if mapped in (TrialState.COMPLETE, TrialState.PRUNED):
            _apply_constraints(self._constraints_func, live, floats, mapped)
        if live._native is None:
            return self._finish_detached(live, mapped, floats)
        return self._finish_native(live, mapped, floats)

    def _tell_finished(
        self, trial: Trial | int, live: Trial | None, skip_if_finished: bool
    ) -> FrozenTrial:
        """``tell`` on a trial that is finished or was never asked here."""
        number = trial if isinstance(trial, int) else trial.number
        if skip_if_finished and number < len(self._atune_study.trials):
            return self._frozen(number)
        if live is None:
            raise ValueError(
                f"Cannot tell trial {number}: it was not asked from this study "
                "or is already finished."
            )
        recorded = self._frozen(number).state
        raise ValueError(f"Cannot tell a {recorded.name} trial.")

    def _finish_native(
        self, live: Trial, mapped: TrialState, floats: list[float] | None
    ) -> FrozenTrial:
        """Record a told trial in the native study; reopen it if that fails."""
        native = live._native
        live._close()
        try:
            live._handle.tell(native, floats, state=_native_label(mapped))
        except BaseException:
            live._native, live._finished = native, False
            raise
        self._live.pop(live.number, None)
        self._settle()
        return self._frozen(live.number)

    def _open_trial(self, trial: Trial | int) -> Trial | None:
        if _is_facade(trial, Trial):
            return trial  # type: ignore[return-value]
        if isinstance(trial, int) and not isinstance(trial, bool):
            return self._live.get(trial)
        raise TypeError(f"trial must be a Trial or a trial number, got {trial!r}")

    def stop(self) -> None:
        """Start no new trial in the running ``optimize``; the trial in flight finishes."""
        self._stop_requested = True
        self._atune_study.stop()

    def enqueue_trial(
        self,
        params: dict[str, Any],
        user_attrs: dict[str, Any] | None = None,
        skip_if_exists: bool = False,
    ) -> None:
        """Evaluate ``params`` (and set ``user_attrs``) in the next trial."""
        if skip_if_exists:
            known = [t.params for t in self._atune_study.trials] + self._enqueued
            if any(
                all(k in seen and seen[k] == v for k, v in params.items())
                for seen in known
            ):
                return
        entry = (dict(params), dict(user_attrs or {}))
        self._enqueued.append(dict(params))
        if not self._queue:
            try:
                self._atune_study.enqueue(entry[0])
            except _atune.AtuneError as error:
                if "no recorded choices" not in str(error):
                    raise
            else:
                self._native_queue.append(entry)
                return
        self._queue.append(entry)

    def add_trial(self, trial: FrozenTrial) -> None:
        """Add finished history; a ``WAITING`` trial is enqueued, as in Optuna."""
        if _state(trial.state) == TrialState.WAITING:
            self.enqueue_trial(trial.params, trial.user_attrs)
            return
        self._atune_study.add_trial(_native_frozen(trial))
        self._settle()

    def add_trials(self, trials: Iterable[FrozenTrial]) -> None:
        for trial in trials:
            self.add_trial(trial)

    # -- reading --------------------------------------------------------------

    def _value_labels(self) -> tuple[str, list[Any]]:
        """The objective column group and its labels, as Optuna names them."""
        names = self.metric_names
        if self._is_multi_objective:
            labels = names if names is not None else list(range(len(self.directions)))
            return "values", labels
        return "value", ["" if names is None else names[0]]

    def trials_dataframe(
        self,
        attrs: tuple[str, ...] = (
            "number",
            "value",
            "datetime_start",
            "datetime_complete",
            "duration",
            "params",
            "user_attrs",
            "system_attrs",
            "state",
        ),
        multi_index: bool = False,
    ) -> Any:
        """The trials as a ``pandas.DataFrame`` with Optuna's column names."""
        try:
            import pandas as pd
        except ModuleNotFoundError as error:
            raise ImportError(
                "trials_dataframe requires pandas; install it with `pip install pandas`"
            ) from error
        labels = self._value_labels()
        rows = [_frame_row(trial, attrs, labels) for trial in self.trials]
        ordered = _frame_columns(attrs, rows)
        if not ordered:
            return pd.DataFrame()
        frame = pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(ordered))
        if not multi_index:
            frame.columns = [
                "_".join(str(part) for part in key if part != "") for key in ordered
            ]
        return frame


def _complete_values(values: Any, n_objectives: int) -> list[float] | None:
    """``values`` as one float per objective, or ``None`` when Optuna fails them."""
    floats = _float_values(values)
    if floats is None or len(floats) != n_objectives:
        return None
    return None if any(math.isnan(value) for value in floats) else floats


def _check_rebuildable(history: list[Any]) -> None:
    """Refuse a rebuild while trials this study did not ask are still running."""
    if any(t.number != index for index, t in enumerate(history)) or any(
        _label(t.state) not in _TERMINAL for t in history
    ):
        raise RuntimeError(
            "atune.optuna: this study cannot be rebuilt while trials it did not "
            "ask are still running"
        )


def _told_outcome(
    state: TrialState | None, values: Any, n_objectives: int, number: int
) -> tuple[TrialState, list[float] | None]:
    """The state and values ``tell`` records, with Optuna's rules.

    ``state=None`` is ``COMPLETE`` with values and ``FAIL`` without. Values
    that are NaN, unconvertible or of the wrong count fail the trial with a
    warning; ``PRUNED`` and ``FAIL`` take no values; other states are refused.
    """
    mapped = None if state is None else _state(state)
    if mapped is None:
        mapped = TrialState.COMPLETE if values is not None else TrialState.FAIL
    if mapped in (TrialState.PRUNED, TrialState.FAIL):
        if values is not None:
            raise ValueError(f"No values should be told for a {mapped.name} trial.")
        return mapped, None
    if mapped is not TrialState.COMPLETE:
        raise ValueError(f"Cannot tell with state {mapped.name}.")
    floats = _complete_values(values, n_objectives)
    if floats is None:
        warnings.warn(
            f"Trial {number} failed because of the following error: "
            f"invalid values {values!r}.",
            UserWarning,
            stacklevel=3,
        )
        return TrialState.FAIL, None
    return mapped, floats


def _caught(
    catch: Iterable[type[Exception]] | type[Exception],
) -> tuple[type[Exception], ...]:
    """``optimize``'s ``catch`` as a tuple: one class or an iterable of them."""
    return (catch,) if isinstance(catch, type) else tuple(catch)


def _workers(n_jobs: int, one_worker: bool) -> int:
    """The worker count for ``n_jobs`` (``-1``: every CPU), or 1 when required."""
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    if n_jobs > 1 and one_worker:
        warnings.warn(
            "atune.optuna: callbacks and the progress bar run on one worker, so "
            f"this study runs with n_jobs=1 instead of {n_jobs}",
            UserWarning,
            stacklevel=3,
        )
        return 1
    return n_jobs


_NESTED_FRAME_ATTRS = (
    "params",
    "user_attrs",
    "system_attrs",
    "intermediate_values",
    "distributions",
)


def _value_cells(
    values: list[float] | None, labels: tuple[str, list[Any]]
) -> dict[tuple[str, Any], Any]:
    """A trial's objective cells; a missing value is ``None``."""
    group, names = labels
    return {
        (group, name): (
            None if values is None or index >= len(values) else values[index]
        )
        for index, name in enumerate(names)
    }


def _frame_row(
    trial: FrozenTrial, attrs: tuple[str, ...], labels: tuple[str, list[Any]]
) -> dict[tuple[str, Any], Any]:
    """One ``trials_dataframe`` row, keyed by Optuna's two-level column names."""
    row: dict[tuple[str, Any], Any] = {}
    for attr in attrs:
        if attr in ("value", "values"):
            row.update(_value_cells(trial.values, labels))
        elif attr == "state":
            row[("state", "")] = trial.state.name
        elif attr in _NESTED_FRAME_ATTRS:
            mapping = getattr(trial, attr)
            for key in mapping:
                value = mapping[key]
                row[(attr, key)] = repr(value) if attr == "distributions" else value
        else:
            row[(attr, "")] = getattr(trial, attr)
    return row


def _frame_columns(
    attrs: tuple[str, ...], rows: list[dict[tuple[str, Any], Any]]
) -> list[tuple[str, Any]]:
    """The columns in ``attrs`` order, nested ones sorted by key, as Optuna's."""
    columns: dict[str, list[tuple[str, Any]]] = {}
    for row in rows:
        for key in row:
            group = columns.setdefault("values" if key[0] == "value" else key[0], [])
            if key not in group:
                group.append(key)
    ordered: list[tuple[str, Any]] = []
    for attr in attrs:
        group = columns.get("values" if attr == "value" else attr, [])
        if attr in _NESTED_FRAME_ATTRS:
            group = sorted(group, key=lambda key: str(key[1]))
        ordered.extend(key for key in group if key not in ordered)
    return ordered


class _Progress:
    """Optuna's ``show_progress_bar``: a tqdm bar over trials, or a warning."""

    def __init__(
        self, enabled: bool, n_trials: int | None, timeout: float | None
    ) -> None:
        self.callback: Callable[[Any, Any], None] | None = None
        self._bar: Any = None
        if not enabled:
            return
        try:
            import tqdm  # type: ignore[import-untyped]
        except ModuleNotFoundError:
            warnings.warn(
                "atune.optuna: show_progress_bar needs tqdm (pip install tqdm)",
                UserWarning,
                stacklevel=3,
            )
            return
        self._bar = tqdm.tqdm(total=n_trials)
        best: list[float] = []

        def update(study: Study, trial: FrozenTrial) -> None:
            self._bar.update(1)
            if not study._is_multi_objective:
                try:
                    best[:] = [study.best_value]
                except ValueError:
                    return
                self._bar.set_description(
                    f"Best trial: {study.best_trial.number}. Best value: {best[0]:.6g}"
                )

        self.callback = update

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()


# -- module functions -------------------------------------------------------------


def _registry(storage: Any) -> dict[str, Study] | None:
    """The named in-memory studies an ``InMemoryStorage`` object holds."""
    if _is_facade(storage, _storages.InMemoryStorage):
        return storage._studies
    return None


def _reuse_registered(
    study_name: str, storage: Any, sampler: Any, pruner: Any, load_if_exists: bool
) -> Study:
    """A named in-memory study that exists: loaded, or Optuna's duplicate error."""
    if load_if_exists:
        return load_study(
            study_name=study_name, storage=storage, sampler=sampler, pruner=pruner
        )
    raise DuplicatedStudyError(
        f"Another study with name '{study_name}' already exists. Please specify a "
        "different name, or reuse the existing one by setting `load_if_exists` "
        "(for Python API) or `--skip-if-exists` flag (for CLI)."
    )


def _warn_independent_joint(sampler: Any) -> None:
    """Warn that a stored joint-sampler study without a space samples independently."""
    if sampler._warn_independent:
        warnings.warn(
            f"{type(sampler).__name__} models a fixed search space; a study stored in "
            "a file records it at creation, so pass create_study(search_space=...). "
            "Without it atune samples each parameter independently.",
            UserWarning,
            stacklevel=4,
        )


def _new_native_study(
    spec: str,
    labels: list[str],
    study_name: str | None,
    sampler: Any,
    pruner: Any,
    search_space: dict[str, Any] | None,
    seed: int | None,
    load_if_exists: bool,
    atune_options: dict[str, Any],
) -> Study:
    """A new facade study on atune; Optuna's defaults fill sampler and pruner."""
    resolved_seed = _resolve_seed(seed, sampler)
    space = _search_space(search_space)
    sampler = _samplers.TPESampler() if sampler is None else sampler
    pruner = _pruners.MedianPruner() if pruner is None else pruner
    joint = _is_joint(sampler)
    if joint and space is None and spec != ":memory:":
        _warn_independent_joint(sampler)
    config: dict[str, Any] = dict(
        direction=labels[0] if len(labels) == 1 else labels,
        seed=resolved_seed,
        name=study_name,
        search_space=space,
        **atune_options,
    )
    native = _create_native(
        spec, sampler, pruner, len(labels), resolved_seed, load_if_exists, config
    )
    study = Study._wrap(native, sampler, pruner, spec, config, resolved_seed)
    study._space_pending = joint and space is None and spec == ":memory:"
    study._settle()
    return study


def _create_native(
    spec: str,
    sampler: Any,
    pruner: Any,
    n_objectives: int,
    seed: int,
    load_if_exists: bool,
    config: dict[str, Any],
) -> Any:
    """``atune.create_study`` for the facade, with Optuna's duplicate error."""
    try:
        return _atune.create_study(
            storage=spec,
            sampler=_samplers._build(sampler, n_objectives, seed),
            scheduler=_pruners._build(pruner),
            load_if_exists=load_if_exists,
            **config,
        )
    except _atune.AtuneError as error:
        if "already holds a study" in str(error):
            raise _duplicate(spec, config["name"], error) from error
        raise


def create_study(
    *,
    storage: Any = None,
    sampler: Any = None,
    pruner: Any = None,
    study_name: str | None = None,
    direction: Any = None,
    load_if_exists: bool = False,
    directions: Sequence[Any] | None = None,
    search_space: dict[str, Any] | None = None,
    seed: int | None = None,
    **atune_options: Any,
) -> Study:
    """Create a study, as :func:`optuna.create_study` does.

    The default sampler is TPE and the default pruner is the median rule, as in
    Optuna. Beyond Optuna's keywords: ``search_space`` declares a fixed space
    of distributions up front, ``seed`` sets the study seed, and any other
    keyword is passed to :func:`atune.create_study` (for example
    ``metric_names`` or ``n_seeds``). A configuration that needs a feature
    atune lacks runs on real Optuna (see :func:`atune.optuna.set_fallback`).
    """
    reason = _fallback.needs_optuna(sampler=sampler, pruner=pruner, storage=storage)
    if reason is not None:
        from . import _on_optuna

        return _on_optuna.create_study(
            reason,
            storage=storage,
            sampler=sampler,
            pruner=pruner,
            study_name=study_name,
            direction=direction,
            load_if_exists=load_if_exists,
            directions=directions,
            seed=seed,
            atune_options=atune_options,
        )
    labels = _directions(direction, directions)
    registry = _registry(storage)
    spec = _storages._spec(storage)
    if spec == ":memory:" and study_name is None:
        study_name = f"no-name-{uuid.uuid4()}"  # Optuna's name for an unnamed study
    if registry is not None and study_name in registry:
        return _reuse_registered(study_name, storage, sampler, pruner, load_if_exists)
    study = _new_native_study(
        spec,
        labels,
        study_name,
        sampler,
        pruner,
        search_space,
        seed,
        load_if_exists,
        atune_options,
    )
    if registry is not None:
        registry[study.study_name] = study
    return study


def _duplicate(spec: str, study_name: str | None, error: Exception) -> Exception:
    """Optuna's ``DuplicatedStudyError``, or why a second name cannot share the file."""
    try:
        existing = _atune.load_study(spec).name
    except _atune.AtuneError:
        existing = None
    if study_name is None or existing is None or existing == study_name:
        return DuplicatedStudyError(str(error))
    return ValueError(
        f"atune.optuna: {spec} already holds the study {existing!r}, and an atune "
        f"storage file holds one study. Store {study_name!r} in its own file, e.g. "
        f"storage='sqlite:///{study_name}.db'."
    )


def load_study(
    *,
    study_name: str | None,
    storage: Any,
    sampler: Any = None,
    pruner: Any = None,
    **atune_options: Any,
) -> Study:
    """Load a study, as :func:`optuna.load_study` does.

    The study keeps the seed it was created with, so a sampler's ``seed`` is
    not used here: the continued study is deterministic either way. A
    scrambled ``QMCSampler`` needs its own ``seed``.
    """
    reason = _fallback.needs_optuna(sampler=sampler, pruner=pruner, storage=storage)
    if reason is not None:
        from . import _on_optuna

        return _on_optuna.load_study(
            reason,
            study_name=study_name,
            storage=storage,
            sampler=sampler,
            pruner=pruner,
            atune_options=atune_options,
        )
    registry = _registry(storage)
    if registry is not None:
        return _load_registered(registry, study_name, sampler, pruner)
    return _load_stored(storage, study_name, sampler, pruner, atune_options)


def _load_stored(
    storage: Any,
    study_name: str | None,
    sampler: Any,
    pruner: Any,
    atune_options: dict[str, Any],
) -> Study:
    """Load a study from an atune storage spec or URL with fresh handles."""
    if (
        _is_facade(sampler, _samplers.QMCSampler)
        and sampler._scramble
        and sampler._seed is None
    ):
        raise ValueError(
            "load_study needs QMCSampler(scramble=True, seed=...) to continue the sequence"
        )
    spec = _storages._spec(storage)
    gp = _is_facade(sampler, _samplers.GPSampler)
    sampler = _samplers.TPESampler() if sampler is None else sampler
    pruner = _pruners.MedianPruner() if pruner is None else pruner
    native = _atune.load_study(
        spec,
        study_name=study_name,
        sampler=_samplers._build(sampler, 1, 0),
        scheduler=_pruners._build(pruner),
        **atune_options,
    )
    if gp and len(native.directions) > 1:
        raise NotImplementedError(
            "atune.optuna: load a multi-objective study with "
            "sampler=atune.samplers.GpEi(multi_objective=True)"
        )
    study = Study._wrap(native, sampler, pruner, spec, None, None)
    study._settle()
    return study


def _load_registered(
    registry: dict[str, Study], study_name: str | None, sampler: Any, pruner: Any
) -> Study:
    if study_name is None:
        if len(registry) != 1:
            raise ValueError(
                "No study_name was given, but the storage holds "
                f"{len(registry)} studies; pass study_name."
            )
        study_name = next(iter(registry))
    if study_name not in registry:
        raise KeyError(f"Record does not exist: no study named {study_name!r}.")
    study = registry[study_name]
    if sampler is not None or pruner is not None:
        if study._live:
            raise RuntimeError(
                "atune.optuna: tell the open trials before loading this study with a "
                "new sampler or pruner"
            )
        if sampler is not None:
            study.sampler = sampler
        if pruner is not None:
            study.pruner = pruner
            study._python_pruner = _pruners._python_pruner(pruner)
        study._rebuild()
    return study


def _study_files(spec: str) -> list[str]:
    """The files an atune storage spec keeps: the store and its side files."""
    if spec.endswith(".atj"):
        return [spec, spec + ".d"]
    return [spec, spec + "-wal", spec + "-shm", spec + "-journal"]


def delete_study(*, study_name: str, storage: Any) -> None:
    """Delete a study, as :func:`optuna.delete_study` does.

    For an atune file this removes the file and its side files, after
    checking that it holds ``study_name``.
    """
    reason = _fallback.needs_optuna(storage=storage)
    if reason is not None:
        from . import _on_optuna

        _on_optuna.call(reason, "delete_study", study_name=study_name, storage=storage)
        return
    registry = _registry(storage)
    if registry is not None:
        _delete_registered(registry, study_name)
    else:
        _delete_files(_storages._spec(storage), study_name)


def _delete_registered(registry: dict[str, Study], study_name: str) -> None:
    """Forget a named in-memory study."""
    if study_name not in registry:
        raise KeyError(f"No such study {study_name}.")
    del registry[study_name]


def _delete_files(spec: str, study_name: str) -> None:
    """Remove an atune file and its side files once it proves to hold ``study_name``."""
    if spec == ":memory:" or not os.path.exists(spec):
        raise KeyError(f"No such study {study_name}.")
    native = _atune.load_study(spec)
    stored = native.name
    del native
    gc.collect()
    if stored != study_name:
        raise KeyError(f"No such study {study_name}; {spec} holds {stored!r}.")
    for path in _study_files(spec):
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)


def get_all_study_names(storage: Any) -> list[str]:
    """The names of the studies ``storage`` holds, as Optuna lists them."""
    reason = _fallback.needs_optuna(storage=storage)
    if reason is not None:
        from . import _on_optuna

        return _on_optuna.call(reason, "get_all_study_names", storage=storage)
    registry = _registry(storage)
    if registry is not None:
        return list(registry)
    spec = _storages._spec(storage)
    if spec == ":memory:" or (
        not spec.startswith("atune://") and not os.path.exists(spec)
    ):
        return []
    return [_atune.load_study(spec).name]


class StudySummary(metaclass=OptunaCompatMeta):
    """Optuna's summary of a stored study."""

    def __init__(
        self,
        study_name: str,
        direction: StudyDirection | None,
        best_trial: FrozenTrial | None,
        user_attrs: dict[str, Any],
        system_attrs: dict[str, Any],
        n_trials: int,
        datetime_start: datetime.datetime | None,
        study_id: int,
        *,
        directions: Sequence[StudyDirection] | None = None,
    ) -> None:
        self.study_name = study_name
        self._directions = (
            list(directions) if directions is not None else [direction]  # type: ignore[list-item]
        )
        self.best_trial = best_trial
        self.user_attrs = user_attrs
        self.system_attrs = system_attrs
        self.n_trials = n_trials
        self.datetime_start = datetime_start
        self._study_id = study_id

    @property
    def direction(self) -> StudyDirection:
        if len(self._directions) > 1:
            raise RuntimeError(
                "This attribute is not available during multi-objective optimization."
            )
        return self._directions[0]

    @property
    def directions(self) -> list[StudyDirection]:
        return list(self._directions)

    def __repr__(self) -> str:
        return f"StudySummary(study_name={self.study_name!r}, n_trials={self.n_trials})"


def get_all_study_summaries(
    storage: Any, include_best_trial: bool = True
) -> list[StudySummary]:
    """Summaries of the studies ``storage`` holds, as Optuna lists them."""
    reason = _fallback.needs_optuna(storage=storage)
    if reason is not None:
        from . import _on_optuna

        return _on_optuna.call(
            reason,
            "get_all_study_summaries",
            storage=storage,
            include_best_trial=include_best_trial,
        )
    summaries = []
    for index, name in enumerate(get_all_study_names(storage)):
        study = load_study(study_name=name, storage=storage)
        trials = study.trials
        best: FrozenTrial | None = None
        if include_best_trial and not study._is_multi_objective:
            try:
                best = study.best_trial
            except ValueError:
                best = None
        starts = [t.datetime_start for t in trials if t.datetime_start is not None]
        summaries.append(
            StudySummary(
                study_name=name,
                direction=None,
                best_trial=best,
                user_attrs=study.user_attrs,
                system_attrs={},
                n_trials=len(trials),
                datetime_start=min(starts) if starts else None,
                study_id=index,
                directions=study.directions,
            )
        )
    return summaries


def _copy_target(source: Any, to_storage: Any, study_name: str) -> Any:
    """The empty copy: same directions and metric names, in ``to_storage``."""
    names = source.metric_names
    options: dict[str, Any] = {}
    if names is not None and _fallback.needs_optuna(storage=to_storage) is None:
        options["metric_names"] = names
    target = create_study(
        study_name=study_name,
        storage=to_storage,
        directions=source.directions,
        **options,
    )
    if names is not None and "metric_names" not in options:
        target.set_metric_names(names)
    return target


def _copy_history(source: Any, target: Any) -> int:
    """Add every trial but the running ones; return how many were skipped."""
    running = 0
    for trial in source.get_trials(deepcopy=False):
        if _state(trial.state) == TrialState.RUNNING:
            running += 1
            continue
        target.add_trial(trial)
    return running


def copy_study(
    *,
    from_study_name: str,
    from_storage: Any,
    to_storage: Any,
    to_study_name: str | None = None,
) -> None:
    """Copy a study's history into another storage, as :func:`optuna.copy_study` does.

    Either side may be an Optuna storage (it then runs on real Optuna), which
    makes this the way to move an Optuna study into an atune file. Running
    trials are not copied; waiting ones are enqueued.
    """
    source = load_study(study_name=from_study_name, storage=from_storage)
    target = _copy_target(source, to_storage, to_study_name or from_study_name)
    for key, value in source.user_attrs.items():
        target.set_user_attr(key, value)
    running = _copy_history(source, target)
    if running:
        warnings.warn(
            f"atune.optuna: copy_study skipped {running} running trial(s)",
            UserWarning,
            stacklevel=2,
        )


class MaxTrialsCallback:
    """Stop ``optimize`` once the study has ``n_trials`` trials in ``states``.

    Counts existing history, like Optuna's. ``states=None`` counts every state.
    """

    def __init__(
        self,
        n_trials: int,
        states: Container[TrialState] | None = (TrialState.COMPLETE,),
    ) -> None:
        self._n_trials = n_trials
        self._states = states

    def __call__(self, study: Study, trial: FrozenTrial) -> None:
        if len(study.get_trials(deepcopy=False, states=self._states)) >= self._n_trials:
            study.stop()


__getattr__ = _delegate.forwarder("optuna.study")
