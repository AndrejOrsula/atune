"""Interoperability between facade objects and real Optuna objects.

Three things live here:

* :class:`OptunaCompatMeta`, the metaclass of the facade's public classes. It
  makes ``isinstance(obj, atune.optuna.X)`` true for a real Optuna ``X`` too,
  so code that checks types works whichever library built the object, and it
  records each instance's constructor arguments so the object can be rebuilt
  as its real Optuna twin when a study runs on Optuna.
* :func:`is_optuna_object` and :func:`is_trial_pruned`, duck-typed checks that
  never import Optuna.
* :func:`to_optuna`, which converts facade objects (distributions, samplers,
  pruners, storages, frozen trials, enums) into real Optuna objects.
"""

from __future__ import annotations

import enum
from types import ModuleType
from typing import Any


def _is_optuna_module(module: str) -> bool:
    return module == "optuna" or module.startswith("optuna.")


def _has_optuna_base(klass: type, name: str | None) -> bool:
    for base in getattr(klass, "__mro__", ()):
        if _is_optuna_module(getattr(base, "__module__", "") or "") and (
            name is None or base.__name__ == name
        ):
            return True
    return False


def is_optuna_object(value: Any, name: str | None = None) -> bool:
    """Whether ``value`` is an instance of a real Optuna class (named ``name``)."""
    return _has_optuna_base(type(value), name)


def forward_public(owner: Any, attribute: str, name: str) -> Any:
    """``name`` from ``owner.<attribute>``, for a wrapper's ``__getattr__``.

    Private names raise ``AttributeError`` before ``attribute`` is read, so a
    wrapper missing ``attribute`` itself does not recurse into ``__getattr__``.
    """
    if name.startswith("_"):
        raise AttributeError(name)
    return getattr(getattr(owner, attribute), name)


def is_trial_pruned(error: BaseException) -> bool:
    """Whether ``error`` is real Optuna's ``TrialPruned`` (e.g. from an integration)."""
    return _has_optuna_base(type(error), "TrialPruned")


class OptunaCompatMeta(type):
    """Metaclass that lets facade classes recognise their real Optuna twins."""

    def _mirror_name(cls) -> str | None:
        if cls.__module__.startswith("atune.optuna"):
            return cls.__name__
        return None  # a user's subclass mirrors nothing

    def __instancecheck__(cls, instance: Any) -> bool:
        if type.__instancecheck__(cls, instance):
            return True
        name = cls._mirror_name()
        return name is not None and _has_optuna_base(type(instance), name)

    def __subclasscheck__(cls, subclass: type) -> bool:
        if type.__subclasscheck__(cls, subclass):
            return True
        name = cls._mirror_name()
        return (
            name is not None
            and isinstance(subclass, type)
            and _has_optuna_base(subclass, name)
        )

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        instance = super().__call__(*args, **kwargs)
        state = getattr(instance, "__dict__", None)
        if state is not None and "_optuna_init" not in state:
            state["_optuna_init"] = (args, kwargs)
        return instance


_REAL_MODULE = {
    "atune.optuna.distributions": "distributions",
    "atune.optuna.samplers": "samplers",
    "atune.optuna.pruners": "pruners",
    "atune.optuna.storages": "storages",
    "atune.optuna.trial": "trial",
    "atune.optuna.study": "study",
}


def to_optuna(value: Any, optuna: ModuleType) -> Any:
    """Return ``value`` with facade objects replaced by real Optuna objects.

    Containers are converted element by element. Objects that are already
    Optuna's, plain data and user-defined classes are returned unchanged, so a
    custom sampler written against Optuna's API reaches Optuna as itself.
    """
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return _enum(value, optuna) if isinstance(value, enum.IntEnum) else value
    if is_optuna_object(value):
        return value
    if isinstance(value, (dict, list)) or type(value) is tuple:
        return _containers(value, optuna)
    if not type(value).__module__.startswith("atune.optuna"):
        return value
    return _facade_object(value, optuna)


def _containers(value: dict | list | tuple, optuna: ModuleType) -> Any:
    """A plain dict, list or tuple with each element converted."""
    if isinstance(value, dict):
        return {key: to_optuna(item, optuna) for key, item in value.items()}
    items = [to_optuna(item, optuna) for item in value]
    return items if isinstance(value, list) else tuple(items)


def _facade_object(value: Any, optuna: ModuleType) -> Any:
    """A facade object as Optuna's: its wrapped study, a copy, or a rebuild."""
    real_study = getattr(value, "_optuna_study", None)
    if real_study is not None:
        return real_study
    name = type(value).__name__
    if name == "FrozenTrial":
        return _frozen_trial(value, optuna)
    if name == "Study":
        from ._adapter import to_optuna_study

        return to_optuna_study(value)
    return _rebuilt_on_optuna(value, optuna)


def _rebuilt_on_optuna(value: Any, optuna: ModuleType) -> Any:
    """The Optuna class of the same name, built from the recorded arguments."""
    submodule = _REAL_MODULE.get(type(value).__module__)
    init = getattr(value, "__dict__", {}).get("_optuna_init")
    if submodule is None or init is None:
        return value
    real_class = getattr(getattr(optuna, submodule), type(value).__name__, None)
    if real_class is None:
        return value
    args, kwargs = init
    return real_class(
        *(to_optuna(arg, optuna) for arg in args),
        **{key: to_optuna(item, optuna) for key, item in kwargs.items()},
    )


def _enum(value: enum.IntEnum, optuna: ModuleType) -> Any:
    name = type(value).__name__
    if name == "TrialState":
        return optuna.trial.TrialState(int(value))
    if name == "StudyDirection":
        return optuna.study.StudyDirection(int(value))
    return value


def _frozen_trial(trial: Any, optuna: ModuleType) -> Any:
    """Return real Optuna terminal history equal to a facade frozen trial."""
    constraints = trial.constraints
    return optuna.trial.create_trial(
        state=optuna.trial.TrialState(int(trial.state)),
        values=trial.values,
        params=trial.params,
        distributions=to_optuna(trial.distributions, optuna),
        user_attrs=trial.user_attrs,
        system_attrs={} if constraints is None else {"constraints": constraints},
        intermediate_values=trial.intermediate_values,
    )
