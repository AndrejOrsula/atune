"""Optuna's ``optuna.exceptions`` names, bound to atune's exception types.

``OptunaError`` *is* :class:`atune.AtuneError` and ``TrialPruned`` *is*
:class:`atune.Pruned`, so an ``except optuna.exceptions.OptunaError`` written
for Optuna catches every error the atune bindings raise, and a
``raise optuna.TrialPruned()`` records the trial pruned.
"""

from __future__ import annotations

import atune as _atune

from . import _delegate

__all__ = [
    "CLIUsageError",
    "DuplicatedStudyError",
    "ExperimentalWarning",
    "OptunaError",
    "OptunaFallbackWarning",
    "StorageInternalError",
    "TrialPruned",
    "UpdateFinishedTrialError",
]

OptunaError = _atune.AtuneError
TrialPruned = _atune.Pruned


class DuplicatedStudyError(OptunaError):
    """``create_study`` found a study in the storage and ``load_if_exists`` is false."""


class StorageInternalError(OptunaError):
    """Kept for ``except`` clauses; atune storage errors raise ``OptunaError``."""


class CLIUsageError(OptunaError):
    """Kept for ``except`` clauses; the facade has no command-line interface."""


class UpdateFinishedTrialError(OptunaError, RuntimeError):
    """Kept for ``except`` clauses; ``Study.tell`` raises ``ValueError`` as Optuna does."""


class ExperimentalWarning(Warning):
    """Optuna's warning category for experimental features."""


class OptunaFallbackWarning(UserWarning):
    """A study runs on real Optuna because it needs a feature atune lacks.

    Issued once per reason; the message says how to stay on atune. Silence it
    with ``warnings.simplefilter("ignore", OptunaFallbackWarning)`` or forbid
    the fallback with :func:`atune.optuna.set_fallback`.
    """


__getattr__ = _delegate.forwarder("optuna.exceptions")
