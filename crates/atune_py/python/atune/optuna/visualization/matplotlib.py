"""Optuna's matplotlib plots, drawn by real Optuna from a snapshot of the atune study."""

from __future__ import annotations

from typing import Any

from .. import _delegate


def __getattr__(name: str) -> Any:
    return _delegate.attribute("optuna.visualization.matplotlib", name)
