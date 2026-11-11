"""Optuna tutorial patterns, run unchanged under ``optuna`` and ``atune.optuna``.

Each pattern is ordinary Optuna 5 code taking the module as ``optuna``. Under
the facade it must run, and it must run on atune: no ``OptunaFallbackWarning``.
The last pattern needs Optuna by design and must fall back with the warning.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import atune.optuna as facade
import optuna as real
import pytest


def conditional_space(optuna: Any, tmp: Path) -> Any:
    def objective(trial: Any) -> float:
        kind = trial.suggest_categorical("classifier", ["svc", "forest"])
        if kind == "svc":
            c = trial.suggest_float("svc_c", 1e-10, 1e10, log=True)
            return abs(math.log10(c))
        depth = trial.suggest_int("max_depth", 2, 32, log=True)
        return 1.0 / depth

    study = optuna.create_study()
    study.optimize(objective, n_trials=20)
    return sorted(study.best_params)[0] in ("classifier",)


def pythonic_loop(optuna: Any, tmp: Path) -> Any:
    def objective(trial: Any) -> float:
        n_layers = trial.suggest_int("n_layers", 1, 3)
        units = [
            trial.suggest_int(f"n_units_l{i}", 4, 128, log=True)
            for i in range(n_layers)
        ]
        return sum(units) / n_layers

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=15)
    return study.best_value > 0


def ask_and_tell(optuna: Any, tmp: Path) -> Any:
    study = optuna.create_study(direction="maximize")
    for _ in range(10):
        trial = study.ask()
        x = trial.suggest_float("x", -10, 10)
        study.tell(trial, -((x - 2) ** 2))
    return len(study.trials)


def batch_ask_and_tell(optuna: Any, tmp: Path) -> Any:
    study = optuna.create_study()
    for _ in range(3):
        trials = [study.ask() for _ in range(4)]
        for trial in trials:
            study.tell(trial, trial.suggest_float("x", -1, 1) ** 2)
    return [t.number for t in study.trials]


def define_and_run(optuna: Any, tmp: Path) -> Any:
    distributions = {
        "x": optuna.distributions.FloatDistribution(-5, 5),
        "y": optuna.distributions.IntDistribution(0, 3),
    }
    study = optuna.create_study()
    for _ in range(8):
        trial = study.ask(distributions)
        study.tell(trial, trial.params["x"] ** 2 + trial.params["y"])
    return sorted(study.best_params)


def pruning(optuna: Any, tmp: Path) -> Any:
    def objective(trial: Any) -> float:
        lr = trial.suggest_float("lr", 1e-4, 1.0, log=True)
        for step in range(20):
            loss = abs(math.log10(lr) + 2) + 1.0 / (step + 1)
            trial.report(loss, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return loss

    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0),
        pruner=optuna.pruners.HyperbandPruner(),
    )
    study.optimize(objective, n_trials=30)
    return {t.state for t in study.trials} <= {
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
    }


def multi_objective(optuna: Any, tmp: Path) -> Any:
    def objective(trial: Any) -> tuple[float, float]:
        x = trial.suggest_float("x", 0, 5)
        y = trial.suggest_float("y", 0, 3)
        return 4 * x**2 + 4 * y**2, (x - 5) ** 2 + (y - 5) ** 2

    study = optuna.create_study(
        directions=["minimize", "minimize"],
        sampler=optuna.samplers.NSGAIISampler(seed=1, population_size=10),
    )
    study.set_metric_names(["v0", "v1"])
    study.optimize(objective, n_trials=30)
    return len(study.best_trials) > 0 and study.metric_names == ["v0", "v1"]


def constraints(optuna: Any, tmp: Path) -> Any:
    def objective(trial: Any) -> float:
        x = trial.suggest_float("x", -15, 30)
        trial.set_user_attr("constraint", (x - 5,))
        return x**2

    sampler = optuna.samplers.TPESampler(
        seed=1, constraints_func=lambda t: t.user_attrs["constraint"]
    )
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=20)
    return len(study.trials)


def rdb_resume(optuna: Any, tmp: Path) -> Any:
    url = f"sqlite:///{tmp / 'example.db'}"
    study = optuna.create_study(study_name="example-study", storage=url)
    study.optimize(lambda t: (t.suggest_float("x", -10, 10) - 2) ** 2, n_trials=3)
    resumed = optuna.create_study(
        study_name="example-study", storage=url, load_if_exists=True
    )
    resumed.optimize(lambda t: (t.suggest_float("x", -10, 10) - 2) ** 2, n_trials=3)
    names = optuna.get_all_study_names(storage=url)
    frame = optuna.load_study(study_name="example-study", storage=url).trials_dataframe(
        attrs=("number", "value", "params", "state")
    )
    return names, len(frame)


def enqueue_and_attrs(optuna: Any, tmp: Path) -> Any:
    study = optuna.create_study()
    study.enqueue_trial({"x": 5, "opt": "sgd"}, user_attrs={"memo": "default"})
    study.enqueue_trial({"x": 0, "opt": "adam"})

    def objective(trial: Any) -> float:
        x = trial.suggest_int("x", 0, 10)
        opt = trial.suggest_categorical("opt", ["adam", "sgd", "rmsprop"])
        trial.set_user_attr("opt_upper", opt.upper())
        return x + (opt == "sgd")

    study.optimize(objective, n_trials=6)
    first = study.trials[0]
    return first.params, first.user_attrs


def callbacks_and_stop(optuna: Any, tmp: Path) -> Any:
    def stop_at(study: Any, trial: Any) -> None:
        if trial.number >= 4:
            study.stop()

    study = optuna.create_study()
    study.optimize(
        lambda t: t.suggest_float("x", 0, 1),
        n_trials=50,
        callbacks=[stop_at, optuna.study.MaxTrialsCallback(40)],
    )
    return len(study.trials)


def add_trials_and_reuse_best(optuna: Any, tmp: Path) -> Any:
    study = optuna.create_study()
    study.add_trial(
        optuna.trial.create_trial(
            params={"x": 2.0},
            distributions={"x": optuna.distributions.FloatDistribution(-10, 10)},
            value=0.0,
        )
    )
    study.optimize(lambda t: (t.suggest_float("x", -10, 10) - 2) ** 2, n_trials=5)
    best = study.best_trial
    fixed = optuna.trial.FixedTrial(study.best_params)
    return best.number, (fixed.suggest_float("x", -10, 10) - 2) ** 2 == study.best_value


def importance_and_plot(optuna: Any, tmp: Path) -> Any:
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(
        lambda t: t.suggest_float("x", -1, 1) ** 2 + 0.01 * t.suggest_float("y", -1, 1),
        n_trials=30,
    )
    importances = optuna.importance.get_param_importances(study)
    figure = optuna.visualization.plot_optimization_history(study)
    return sorted(importances), type(figure).__name__


def study_management(optuna: Any, tmp: Path) -> Any:
    storage = optuna.storages.InMemoryStorage()
    for name in ("a", "b"):
        optuna.create_study(study_name=name, storage=storage).optimize(
            lambda t: t.suggest_float("x", 0, 1), n_trials=2
        )
    optuna.delete_study(study_name="a", storage=storage)
    summaries = optuna.get_all_study_summaries(storage)
    return [(s.study_name, s.n_trials) for s in summaries]


# A bar CMA-ES clears on the 2-D sphere in 150 trials (worst of seeds 0-9:
# 6.8e-5) and random search does not (best of seeds 0-9: 7.4e-4 on the facade,
# 1.4e-3 on Optuna; a random draw lands under it with probability about
# 8.7e-6).
SPHERE_BAR = 1e-4


def sphere_best(optuna: Any, sampler: Any) -> float:
    study = optuna.create_study(sampler=sampler)
    study.optimize(
        lambda t: t.suggest_float("x", -3, 3) ** 2 + t.suggest_float("y", -3, 3) ** 2,
        n_trials=150,
    )
    return study.best_value


def cma_es_in_memory(optuna: Any, tmp: Path) -> Any:
    return sphere_best(optuna, optuna.samplers.CmaEsSampler(seed=0)) < SPHERE_BAR


ON_ATUNE = [
    conditional_space,
    pythonic_loop,
    ask_and_tell,
    batch_ask_and_tell,
    define_and_run,
    pruning,
    multi_objective,
    constraints,
    rdb_resume,
    enqueue_and_attrs,
    callbacks_and_stop,
    add_trials_and_reuse_best,
    importance_and_plot,
    study_management,
    cma_es_in_memory,
]


@pytest.fixture(autouse=True)
def quiet() -> Any:
    real.logging.set_verbosity(real.logging.WARNING)
    from atune.optuna import _fallback

    _fallback._warned.clear()
    yield


@pytest.mark.parametrize("pattern", ON_ATUNE, ids=lambda p: p.__name__)
def test_tutorial_pattern_runs_on_atune_as_on_optuna(
    pattern: Any, tmp_path: Path
) -> None:
    if pattern is importance_and_plot:
        pytest.importorskip("plotly")
    (tmp_path / "optuna").mkdir()
    (tmp_path / "atune").mkdir()
    try:
        expected = pattern(real, tmp_path / "optuna")
    except ModuleNotFoundError as missing:  # Optuna's CmaEsSampler needs `cmaes`
        assert pattern is cma_es_in_memory and missing.name == "cmaes"
        expected = True  # the facade runs CMA-ES on atune without it
    with warnings.catch_warnings():
        warnings.simplefilter("error", facade.exceptions.OptunaFallbackWarning)
        actual = pattern(facade, tmp_path / "atune")
    assert actual == expected


def test_cma_es_on_atune_clears_the_bar(tmp_path: Path) -> None:
    """The facade's CMA-ES really optimizes, not only matches Optuna."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", facade.exceptions.OptunaFallbackWarning)
        assert cma_es_in_memory(facade, tmp_path) is True


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "atune"])
def test_random_search_misses_the_cma_es_bar(optuna: Any) -> None:
    """The CMA-ES pattern's bar tells CMA-ES apart from random search."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", facade.exceptions.OptunaFallbackWarning)
        best = sphere_best(optuna, optuna.samplers.RandomSampler(seed=0))
    assert best >= SPHERE_BAR


def test_a_custom_sampler_pattern_falls_back_to_optuna() -> None:
    class Halving(real.samplers.BaseSampler):
        """A user sampler written against Optuna's API."""

        def infer_relative_search_space(self, study: Any, trial: Any) -> dict[str, Any]:
            return {}

        def sample_relative(self, study: Any, trial: Any, space: Any) -> dict[str, Any]:
            return {}

        def sample_independent(
            self, study: Any, trial: Any, name: str, distribution: Any
        ) -> Any:
            return distribution.low + (distribution.high - distribution.low) / (
                2 + trial.number
            )

    with pytest.warns(facade.exceptions.OptunaFallbackWarning):
        study = facade.create_study(sampler=Halving())
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=4)
    assert [round(t.params["x"], 3) for t in study.trials] == [0.5, 0.333, 0.25, 0.2]
