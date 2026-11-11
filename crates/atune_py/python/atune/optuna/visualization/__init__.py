"""Optuna's plots, drawn by real Optuna from a snapshot of the atune study.

``atune.optuna.visualization.plot_optimization_history(study)`` and every other
``optuna.visualization`` function accept an ``atune.optuna`` study (or a
list of them): each call copies the study with
:func:`atune.optuna.to_optuna_study` and passes the copy to Optuna. Install
``atune[optuna]`` and plotly; ``visualization.matplotlib`` needs matplotlib.
"""

from __future__ import annotations

import importlib
from typing import Any

from .. import _delegate


def __getattr__(name: str) -> Any:
    if name == "matplotlib":
        return importlib.import_module(".matplotlib", __name__)
    return _delegate.attribute("optuna.visualization", name)
