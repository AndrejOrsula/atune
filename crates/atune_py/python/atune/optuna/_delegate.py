"""Call real Optuna on a snapshot of an atune study."""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable
from types import ModuleType
from typing import Any

import atune as _atune


def optuna_module(name: str) -> ModuleType:
    """Import ``name`` from a real Optuna installation, naming the extra if absent."""
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name is None or not name.startswith(error.name.split(".")[0]):
            raise
        raise ImportError(
            f"atune.optuna delegates {name} to Optuna; install the optional extra: "
            "pip install 'atune[optuna]' (plots also need plotly or matplotlib)"
        ) from error
    from . import logging as _logging

    _logging._apply()
    return module


def forwarder(module: str) -> Callable[[str], Any]:
    """A module ``__getattr__`` resolving names the facade lacks on Optuna's ``module``."""

    def __getattr__(name: str) -> Any:
        return attribute(module, name)

    __getattr__.__doc__ = (
        f"Optuna's own ``{module}.<name>`` for a name the facade does not define."
    )
    return __getattr__


def snapshot(value: Any) -> Any:
    """Replace atune studies and facade objects in ``value`` with Optuna's.

    An atune-backed study becomes an in-memory Optuna snapshot; a study that
    already runs on Optuna passes its Optuna study; facade distributions,
    samplers, frozen trials and enums become their Optuna twins.
    """
    from ._adapter import to_optuna_study
    from ._compat import to_optuna

    if isinstance(value, _atune.Study):
        return to_optuna_study(value)
    if isinstance(value, (list, tuple)) and any(
        isinstance(v, _atune.Study) or _is_facade_study(v) for v in value
    ):
        return type(value)(snapshot(v) for v in value)
    return to_optuna(value, optuna_module("optuna"))


def _is_facade_study(value: Any) -> bool:
    from .study import Study

    return type.__instancecheck__(Study, value)


def attribute(module: str, name: str) -> Any:
    """Return Optuna's ``module.name``, wrapping functions to accept facade objects.

    Raises ``AttributeError`` when Optuna has no such name either or is not
    installed (naming the extra), so ``hasattr`` keeps working.
    """
    facade = "atune" + module[len("optuna") :]
    if name.startswith("_"):
        raise AttributeError(f"module {facade!r} has no attribute {name!r}")
    try:
        real = optuna_module(module)
    except ImportError:
        raise AttributeError(
            f"module {facade!r} has no attribute {name!r}; atune.optuna forwards "
            f"{module}.{name} to Optuna, which is not installed "
            "(pip install 'atune[optuna]')"
        ) from None
    target = getattr(real, name)
    if isinstance(target, (type, ModuleType)) or not callable(target):
        return target

    @functools.wraps(target)
    def call(*args: Any, **kwargs: Any) -> Any:
        return target(
            *(snapshot(arg) for arg in args),
            **{key: snapshot(value) for key, value in kwargs.items()},
        )

    return call
