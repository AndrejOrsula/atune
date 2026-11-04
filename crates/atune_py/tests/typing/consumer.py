"""Static consumer fixture for the installed atune wheel.

The fixture intentionally constructs every public sampler and scheduler
factory and both in-run population controllers. It is checked against the
wheel, not the source tree, so a missing subpackage stub or an omitted wheel
file fails the same way for users.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy.typing
from atune.pb2 import InRunPopulation, Ipbt
from atune.samplers import (
    Auto,
    Carbs,
    CmaEs,
    Dehb,
    GpEi,
    Grid,
    Nsga2,
    Qmc,
    Random,
    Sampler,
    Tpe,
)
from atune.schedulers import (
    Asha,
    FreezeThaw,
    Hyperband,
    Median,
    Patient,
    Pbt,
    Percentile,
    Scheduler,
    Wilcoxon,
)

import atune
from atune import Mabc, OnlineTuner, OptunaImportReport, PbtLite, Study

samplers: tuple[Sampler, ...] = (
    CmaEs(),
    Dehb(1, 8),
    Grid({"width": [16, 32]}),
    Nsga2(),
    Qmc(),
    Random(),
    Tpe(constraints=True),
    GpEi(n_startup_trials=2),
    Carbs(),
    Auto({"x": {"kind": "float", "low": -1.0, "high": 1.0}}, n_trials=16),
)

schedulers: tuple[Scheduler, ...] = (
    Asha(1, 8),
    FreezeThaw(1, min_points=4, reduction_factor=2, kappa=1.0, objective=0),
    Hyperband(1, 8),
    Median(),
    Patient(1, Median()),
    Pbt(1),
    Percentile(50.0),
    Wilcoxon(),
)


def objective(trial: atune.Trial) -> float:
    value = trial.suggest_float("x", -1.0, 1.0)
    trial.set_constraint("limit", value - 0.8)
    named: dict[str, float] = trial.constraints
    assert "limit" in named
    return value * value


def build_study() -> Study:
    return atune.create_study(sampler=samplers[0], scheduler=schedulers[0])


study = build_study()
study.optimize(objective, n_trials=1)

diagnosis: dict[str, Any] = study.diagnose(sampler="tpe")
frozen_trial: atune.FrozenTrial = study.trials[0]
categorical_labels: dict[str, tuple[list[str], str]] = frozen_trial.categorical_labels
constraints: list[float] | None = frozen_trial.constraints
dataframe: dict[str, numpy.typing.NDArray[Any] | list[Any]] = study.trials_dataframe()


history = atune.create_trial(value=1.0, constraints={"limit": -1})
study.add_trial(history)
study.add_trials(iter([history]))
callback = atune.MaxTrialsCallback(5, states=[atune.TrialState.COMPLETE])
study.optimize(objective, callbacks=[callback])
multi = atune.create_study(
    directions=["minimize", "maximize"],
    sampler=Nsga2(),
    search_space={"x": {"kind": "float", "low": -1.0, "high": 1.0}},
)


def optuna_files(directory: Path) -> OptunaImportReport:
    study.export_optuna_journal(directory / "study.log")
    study.export_optuna_rdb(str(directory / "study.db"))
    report = atune.import_optuna_journal(
        directory / "study.log",
        str(directory / "imported.atj"),
        max_source_bytes=1 << 20,
        max_operations=1024,
    )
    skipped: list[str] = report.skipped
    counts: tuple[int, ...] = (
        report.parsed,
        report.attempted,
        report.committed,
        report.incompatible,
        report.studies,
        report.trials,
        report.skipped_total,
    )
    assert len(counts) == 7 and isinstance(skipped, list)
    return report


population_space: dict[str, dict[str, Any]] = {
    "x": {"kind": "float", "low": 0.0, "high": 1.0}
}
population = InRunPopulation(population_space, 4, initial={0: {"x": 0.5}}, seed=9)
population_members: int = population.members
population_observations: int = population.observations
population_params: dict[str, float | int] = population.params(0)
population_lineage: list[dict[str, Any]] = population.lineage(0)
population_best: int | None = population.best()
population.report(0, 0.0, 1.0, feasible=True)
population_exploits: list[dict[str, Any]] = population.decide()
population_snapshot: bytes = population.snapshot()
population.restore(population_snapshot)

ipbt = Ipbt(population_space, 4, 10.0, 1.0, shrink=0.2, perturb=0.1, seed=9)
ipbt_members: int = ipbt.members
ipbt_slots: int = ipbt.slots
ipbt_round: dict[str, Any] | None = ipbt.round()
ipbt_params: dict[str, float | int] = ipbt.params(0)
ipbt.report_start(0, 1.0)
ipbt.report(0, 2.0)
ipbt_best: dict[str, Any] | None = ipbt.best()
ipbt_restarts: int = ipbt.restarts
ipbt_clock: float = ipbt.clock
ipbt_snapshot: bytes = ipbt.snapshot()
ipbt.restore(ipbt_snapshot)

online_clusters: dict[str, list[float]] = {"learning_rate": [0.01, 0.02, 0.04]}
online_policy: Mabc = Mabc()
pbt_lite_policy: PbtLite = PbtLite(3, down=0.7, up=1.3)
mabc_tuner: OnlineTuner = OnlineTuner(online_clusters, policy=online_policy)
first_suggestion: dict[str, float] = mabc_tuner.suggest()
mabc_tuner.observe(0.25)
online = OnlineTuner(
    online_clusters,
    direction=atune.StudyDirection.MAXIMIZE,
    seed=7,
    policy=pbt_lite_policy,
    flush_every=2,
)
suggested: dict[str, float] = online.suggest()
online.observe(0.5)
online_rounds: int = online.rounds
online_clusters_count: int = online.clusters
online_direction: atune.StudyDirection = online.direction
online_boundary: bool = online.is_flush_boundary
online_snapshot: bytes = online.snapshot()
restored_online = OnlineTuner(online_clusters, policy=pbt_lite_policy)
restored_online.restore(online_snapshot)
restored_suggestion: dict[str, float] = restored_online.suggest()


def decide_ipbt(controller: Ipbt) -> list[dict[str, Any]]:
    return controller.decide()
