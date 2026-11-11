"""Run a study on real Optuna when it needs something atune does not have.

atune runs every study it can. A study whose configuration needs a feature
atune lacks (a custom Python sampler, an Optuna option with no atune
equivalent, an Optuna database or journal file) runs on a real Optuna
installation instead, behind the same facade :class:`~atune.optuna.study.Study`
interface, and the facade warns once per reason with
:class:`~atune.optuna.exceptions.OptunaFallbackWarning`. Without Optuna, or with
the fallback switched off by :func:`set_fallback`, the same configuration raises
``NotImplementedError`` naming the reason and the atune alternative.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import warnings
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import atune as _atune

from . import _delegate
from ._compat import is_optuna_object, is_trial_pruned

# Why a study needs Optuna, and how to stay on atune instead.
Reason = tuple[str, str]

_enabled = True
_warned: set[str] = set()


def set_fallback(enabled: bool) -> None:
    """Allow (``True``, the default) or forbid running studies on real Optuna.

    With the fallback forbidden, a study that needs a feature atune lacks
    raises ``NotImplementedError`` instead of running on Optuna, which makes
    sure a script runs on atune or not at all.
    """
    global _enabled
    _enabled = bool(enabled)


def get_fallback() -> bool:
    """Whether studies that need Optuna may run on it (see :func:`set_fallback`)."""
    return _enabled


def optuna_for(reason: Reason) -> ModuleType:
    """Return real Optuna for a study that needs it, or raise why it cannot run."""
    what, hint = reason
    if not _enabled:
        raise NotImplementedError(
            f"atune.optuna: {what} is not available on atune; {hint}. "
            "(The Optuna fallback is off; atune.optuna.set_fallback(True) turns it on.)"
        )
    try:
        optuna = _delegate.optuna_module("optuna")
    except ImportError:
        raise NotImplementedError(
            f"atune.optuna: {what} is not available on atune; {hint}. "
            "Or install Optuna (pip install optuna) and the study runs on Optuna."
        ) from None
    if what not in _warned:
        _warned.add(what)
        warnings.warn(
            f"atune.optuna: {what} is not available on atune, so this study runs on "
            f"Optuna {optuna.__version__}. To stay on atune: {hint}.",
            _warning_category(),
            stacklevel=_user_stacklevel(),
        )
    return optuna


def _warning_category() -> type[Warning]:
    from .exceptions import OptunaFallbackWarning

    return OptunaFallbackWarning


def _user_stacklevel() -> int:
    """The stack level of the first frame outside this package."""
    import sys

    frame = sys._getframe(1)
    level = 1
    package = os.path.dirname(__file__)
    while frame is not None and os.path.dirname(frame.f_code.co_filename) == package:
        frame = frame.f_back  # type: ignore[assignment]
        level += 1
    return level


# -- deciding ------------------------------------------------------------------


def needs_optuna(
    *, sampler: Any = None, pruner: Any = None, storage: Any = None
) -> Reason | None:
    """Why a study with these arguments must run on Optuna, or ``None``."""
    return (
        _storage_reason(storage) or _sampler_reason(sampler) or _pruner_reason(pruner)
    )


def _recorded(value: Any) -> Reason | None:
    return getattr(value, "__dict__", {}).get("_needs_optuna")


def _sampler_reason(sampler: Any) -> Reason | None:
    from .samplers import BaseSampler

    if sampler is None or isinstance(sampler, _atune.samplers.Sampler):
        return None
    if is_optuna_object(sampler):
        return _optuna_object(sampler, "samplers")
    recorded = _recorded(sampler)
    if recorded is not None:
        return recorded
    if not type(sampler).__module__.startswith("atune.optuna") or not isinstance(
        sampler, BaseSampler
    ):
        return (
            f"the custom sampler {type(sampler).__name__}",
            "atune's samplers run in Rust; use one of atune.optuna.samplers or "
            "atune.samplers",
        )
    return None


def _pruner_reason(pruner: Any) -> Reason | None:
    if pruner is None or isinstance(pruner, _atune.schedulers.Scheduler):
        return None
    if is_optuna_object(pruner):
        return _optuna_object(pruner, "pruners")
    return _recorded(pruner)


def _storage_reason(storage: Any) -> Reason | None:
    if storage is None:
        return None
    if is_optuna_object(storage):
        return _optuna_object(storage, "storages")
    recorded = _recorded(storage)
    if recorded is not None:
        return recorded
    if isinstance(storage, str):
        return url_reason(storage)
    path = getattr(storage, "_spec", None)
    if isinstance(path, str) and is_optuna_sqlite(path):
        return _OPTUNA_DATABASE
    return None


_OPTUNA_DATABASE: Reason = (
    "a database written by Optuna",
    "copy it into an atune file with atune.optuna.copy_study(from_study_name=..., "
    "from_storage=<Optuna URL>, to_storage='sqlite:///atune.db')",
)


def url_reason(url: str) -> Reason | None:
    """Why the storage URL ``url`` needs Optuna, or ``None`` for an atune spec."""
    if url.startswith("sqlite:///"):
        path = url[len("sqlite:///") :]
        if path not in ("", ":memory:") and is_optuna_sqlite(path):
            return _OPTUNA_DATABASE
        return None
    scheme, separator, _ = url.partition("://")
    if separator and scheme not in ("atune", "sqlite"):
        return (
            f"the {scheme.split('+')[0]} storage",
            "use an atune storage: sqlite:///study.db, a study.atj journal, or an "
            "`atune serve` server at atune://host:port",
        )
    return None


def is_optuna_sqlite(path: str) -> bool:
    """Whether ``path`` is an existing SQLite file with Optuna's schema."""
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as handle:
            if handle.read(16) != b"SQLite format 3\x00":
                return False
        uri = "file:" + os.path.abspath(path) + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
    except (OSError, sqlite3.Error):
        return False
    return {"studies", "trials", "version_info"} <= tables


def _optuna_object(value: Any, module: str) -> Reason:
    name = type(value).__name__
    return (
        f"Optuna's own {name} object",
        f"build it from atune.optuna.{module} (import atune.optuna as optuna) instead "
        "of the optuna package",
    )


# -- errors --------------------------------------------------------------------


@contextlib.contextmanager
def translated_errors() -> Iterator[None]:
    """Re-raise real Optuna exceptions as the facade's exception types."""
    from . import exceptions

    try:
        yield
    except BaseException as error:
        if not is_optuna_object(error):
            raise
        name = type(error).__name__
        if name == "TrialPruned":
            raise exceptions.TrialPruned(*error.args) from error
        facade = getattr(exceptions, name, None)
        if isinstance(facade, type) and issubclass(facade, BaseException):
            raise facade(*error.args) from error
        if isinstance(error, Exception):
            raise exceptions.OptunaError(str(error)) from error
        raise


def is_pruned_error(error: BaseException) -> bool:
    """Whether ``error`` prunes a trial: the facade's or Optuna's ``TrialPruned``."""
    return isinstance(error, _atune.Pruned) or is_trial_pruned(error)
