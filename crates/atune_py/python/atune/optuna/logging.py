"""Optuna's ``optuna.logging`` controls, kept so scripts that call them run.

atune does not log trial results through Python ``logging``; the Rust core
emits ``tracing`` events and binaries decide what to print. The verbosity set
here is remembered and returned by :func:`get_verbosity`, and is applied to a
real Optuna installation when the facade delegates plots or importance to it,
so ``set_verbosity(WARNING)`` also quiets those calls. The handler and
propagation switches are remembered and applied the same way, since atune
installs no handler of its own. :func:`get_logger` returns a standard library
logger.
"""

from __future__ import annotations

import logging as _logging

__all__ = [
    "CRITICAL",
    "DEBUG",
    "ERROR",
    "FATAL",
    "INFO",
    "WARN",
    "WARNING",
    "disable_default_handler",
    "disable_propagation",
    "enable_default_handler",
    "enable_propagation",
    "get_logger",
    "get_verbosity",
    "set_verbosity",
]

CRITICAL = _logging.CRITICAL
FATAL = _logging.FATAL
ERROR = _logging.ERROR
WARNING = _logging.WARNING
WARN = _logging.WARN
INFO = _logging.INFO
DEBUG = _logging.DEBUG

_verbosity = INFO
_explicit = False
# The last handler and propagation switch calls, replayed on real Optuna.
_switches: dict[str, str] = {}


def get_logger(name: str) -> _logging.Logger:
    """Return the standard library logger named ``name``."""
    return _logging.getLogger(name)


def get_verbosity() -> int:
    """Return the level last passed to :func:`set_verbosity` (``INFO`` initially)."""
    return _verbosity


def set_verbosity(verbosity: int) -> None:
    """Remember ``verbosity`` for delegated Optuna calls; atune itself prints no trial lines."""
    global _verbosity, _explicit
    _verbosity = int(verbosity)
    _explicit = True
    _apply()


def _apply() -> None:
    """Pass an explicit verbosity on to real Optuna once it has been imported."""
    import sys

    real = sys.modules.get("optuna.logging")
    if real is None:
        return
    if _explicit:
        real.set_verbosity(_verbosity)
    for call in _switches.values():
        getattr(real, call)()


def _switch(kind: str, call: str) -> None:
    _switches[kind] = call
    _apply()


def disable_default_handler() -> None:
    """Remove real Optuna's default handler for delegated calls; atune has none."""
    _switch("handler", "disable_default_handler")


def enable_default_handler() -> None:
    """Restore real Optuna's default handler for delegated calls."""
    _switch("handler", "enable_default_handler")


def disable_propagation() -> None:
    """Stop real Optuna's logger propagating to the root logger."""
    _switch("propagation", "disable_propagation")


def enable_propagation() -> None:
    """Let real Optuna's logger propagate to the root logger."""
    _switch("propagation", "enable_propagation")
