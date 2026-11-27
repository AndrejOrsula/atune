"""Optuna plots for atune studies, rendered by real Optuna from a snapshot.

``atune.optuna.visualization.plot_optimization_history(study)`` and other
``optuna.visualization`` functions accept an ``atune.optuna`` study or a list
of studies. Each call copies the study with :func:`atune.optuna.to_optuna_study`
and passes the copy to Optuna. Install ``atune[optuna]`` and plotly. The
``visualization.matplotlib`` module also requires matplotlib.
"""

from __future__ import annotations

import importlib
from typing import Any

from .. import _delegate


def __getattr__(name: str) -> Any:
    if name == "matplotlib":
        return importlib.import_module(".matplotlib", __name__)
    return _delegate.attribute("optuna.visualization", name)
