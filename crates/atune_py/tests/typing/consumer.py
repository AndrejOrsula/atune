"""Static consumer fixture for the installed atune wheel.

The fixture intentionally constructs every public sampler and scheduler
factory. It is checked against the wheel, not the source tree, so a missing
subpackage stub or an omitted wheel file fails the same way for users.
"""

from __future__ import annotations

from typing import Any

import numpy.typing
from atune.samplers import CmaEs, Dehb, Grid, Nsga2, Qmc, Random, Sampler, Tpe
from atune.schedulers import (
    Asha,
    Hyperband,
    Median,
    Patient,
    Pbt,
    Percentile,
    Scheduler,
    Wilcoxon,
)

import atune
from atune import Study

samplers: tuple[Sampler, ...] = (
    CmaEs(),
    Dehb(1, 8),
    Grid({"width": [16, 32]}),
    Nsga2(),
    Qmc(),
    Random(),
    Tpe(),
)

schedulers: tuple[Scheduler, ...] = (
    Asha(1, 8),
    Hyperband(1, 8),
    Median(),
    Patient(1, Median()),
    Pbt(1),
    Percentile(50.0),
    Wilcoxon(),
)


def objective(trial: atune.Trial) -> float:
    value = trial.suggest_float("x", -1.0, 1.0)
    return value * value


def build_study() -> Study:
    return atune.create_study(sampler=samplers[0], scheduler=schedulers[0])


study = build_study()
study.optimize(objective, n_trials=1)

frozen_trial: atune.FrozenTrial = study.trials[0]
constraints: list[float] | None = frozen_trial.constraints
dataframe: dict[str, numpy.typing.NDArray[Any] | list[Any]] = study.trials_dataframe()
