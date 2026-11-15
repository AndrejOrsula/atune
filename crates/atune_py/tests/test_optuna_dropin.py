"""Installed-wheel gate for the facade: ``import atune.optuna as optuna``.

Runs beside ``test_optuna_adapter.py`` against Optuna 5.0.0. The facade must
expose Optuna's names and keywords (checked against the real package), run a
typical Optuna script unchanged, and run what atune lacks on Optuna itself.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import math
import subprocess
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import atune.optuna as facade
import optuna as real
import pytest

import atune


@pytest.fixture(autouse=True)
def pinned_wheel() -> None:
    assert real.__version__ == "5.0.0", "the facade gate requires Optuna 5.0.0"
    assert "site-packages" in str(Path(atune.__file__).resolve())
    assert importlib.metadata.version("atune") == atune.__version__
    real.logging.set_verbosity(real.logging.WARNING)


@pytest.fixture(autouse=True)
def fallback_defaults() -> Any:
    """Each test starts with the fallback on and its once-per-reason warnings unsent."""
    from atune.optuna import _fallback

    _fallback._warned.clear()
    yield
    facade.set_fallback(True)


# Names Optuna 5.0.0 exports that the facade does not define itself; it forwards
# them to an installed Optuna (private names are never forwarded).
FORWARDED = {
    "": {"artifacts", "integration", "search_space", "version", "__version__"},
    "samplers": {"BaseGASampler", "nsgaii"},
    "storages": {
        "BaseJournalLogStorage",
        "JournalRedisStorage",
        "JournalFileSymlinkLock",
        "JournalFileOpenLock",
        "RetryHeartbeatStaleTrialCallback",
        "RetryFailedTrialCallback",
        "_CachedStorage",
        "fail_stale_trials",
        "GrpcStorageProxy",
        "run_grpc_proxy_server",
    },
}


@pytest.mark.parametrize(
    "module", ["", "samplers", "pruners", "trial", "study", "storages"]
)
def test_every_optuna_export_is_defined_or_forwarded(module: str) -> None:
    source = real if not module else getattr(real, module)
    target = facade if not module else getattr(facade, module)
    forwarded = FORWARDED.get(module, set())
    assert sorted(n for n in source.__all__ if n not in vars(target)) == sorted(
        forwarded
    )
    for name in forwarded:
        if name.startswith("_"):
            assert not hasattr(target, name)
        else:
            value, expected = getattr(target, name), getattr(source, name)
            if isinstance(expected, types.ModuleType):  # Optuna imports some lazily
                assert value.__name__ == expected.__name__
            else:  # functions are wrapped to accept facade objects
                assert getattr(value, "__wrapped__", value) is expected


def test_forwarding_without_optuna_names_the_install() -> None:
    program = (
        "import sys; sys.modules['optuna'] = None\n"
        "import atune.optuna as optuna\n"
        "assert not hasattr(optuna, 'integration')\n"
        "try:\n"
        "    optuna.artifacts\n"
        "except AttributeError as error:\n"
        "    assert 'pip install' in str(error), error\n"
        "try:\n"
        "    optuna.create_study(sampler=optuna.samplers.BruteForceSampler())\n"
        "except NotImplementedError as error:\n"
        "    assert 'install Optuna' in str(error), error\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", program], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_optuna_submodules_and_integrations_import_through_the_facade() -> None:
    import atune.optuna.integration as integration
    import atune.optuna.terminator as terminator
    from atune.optuna.artifacts import FileSystemArtifactStore

    assert integration.__name__ == "optuna.integration"
    assert terminator is real.terminator
    assert FileSystemArtifactStore is real.artifacts.FileSystemArtifactStore
    from atune.optuna.samplers.nsgaii import UniformCrossover
    from atune.optuna.storages.journal import JournalFileBackend

    assert JournalFileBackend is real.storages.journal.JournalFileBackend
    assert UniformCrossover is real.samplers.nsgaii.UniformCrossover
    with pytest.raises(ModuleNotFoundError):
        import atune.optuna.storages.no_such_module  # noqa: F401
    assert facade.search_space is real.search_space


def _params(callable_: Any) -> list[str]:
    return [
        name
        for name, parameter in inspect.signature(callable_).parameters.items()
        if name != "self"
        and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL)
    ]


SIGNATURES = [
    "create_study",
    "load_study",
    "create_trial",
    "study.Study.optimize",
    "study.Study.ask",
    "study.Study.tell",
    "study.Study.enqueue_trial",
    "study.Study.get_trials",
    "study.Study.trials_dataframe",
    "study.Study.set_metric_names",
    "study.Study.add_trial",
    "study.MaxTrialsCallback.__init__",
    "trial.Trial.suggest_float",
    "trial.Trial.suggest_int",
    "trial.Trial.suggest_categorical",
    "trial.Trial.report",
    "trial.Trial.should_prune",
    "trial.Trial.set_user_attr",
    "trial.FixedTrial.__init__",
    "importance.get_param_importances",
    "distributions.FloatDistribution.__init__",
    "distributions.IntDistribution.__init__",
    "distributions.CategoricalDistribution.__init__",
    "samplers.RandomSampler.__init__",
    "samplers.TPESampler.__init__",
    "samplers.GridSampler.__init__",
    "samplers.QMCSampler.__init__",
    "samplers.CmaEsSampler.__init__",
    "samplers.NSGAIISampler.__init__",
    "samplers.NSGAIIISampler.__init__",
    "samplers.GPSampler.__init__",
    "pruners.MedianPruner.__init__",
    "pruners.PercentilePruner.__init__",
    "pruners.SuccessiveHalvingPruner.__init__",
    "pruners.HyperbandPruner.__init__",
    "pruners.PatientPruner.__init__",
    "pruners.WilcoxonPruner.__init__",
    "storages.RDBStorage.__init__",
]


def _resolve(root: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        root = getattr(root, part)
    return root


@pytest.mark.parametrize("dotted", SIGNATURES)
def test_optuna_parameters_are_accepted_in_order(dotted: str) -> None:
    """Every Optuna parameter exists, in Optuna's order, with the same kind."""
    expected = inspect.signature(_resolve(real, dotted)).parameters
    actual = inspect.signature(_resolve(facade, dotted)).parameters
    names = [n for n in expected if n != "self"]
    assert [n for n in actual if n in expected and n != "self"] == names
    for name in names:
        assert actual[name].kind == expected[name].kind, (dotted, name)
        if expected[name].default is inspect.Parameter.empty:
            assert actual[name].default is inspect.Parameter.empty, (dotted, name)


def test_importing_the_facade_does_not_import_optuna() -> None:
    program = (
        "import sys, atune.optuna as optuna\n"
        "s = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=1))\n"
        "s.optimize(lambda t: t.suggest_float('x', 0, 1), n_trials=3)\n"
        "optuna.importance.get_param_importances(s)\n"
        "assert 'optuna' not in sys.modules, sorted(m for m in sys.modules if 'optuna' in m)\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", program],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def typical_script(optuna: Any) -> dict[str, Any]:
    """An Optuna 5 script, run unchanged against either module."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: Any) -> float:
        x = trial.suggest_float("x", -10.0, 10.0)
        lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
        layers = trial.suggest_int("layers", 1, 4)
        opt = trial.suggest_categorical("opt", ["adam", "sgd"])
        trial.set_user_attr("tag", "run")
        loss = (x - 2.0) ** 2 + layers * 0.1 + (opt == "sgd") + abs(math.log10(lr) + 3)
        for step in range(4):
            trial.report(loss + (3 - step), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return loss

    study = optuna.create_study(
        study_name="demo",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=5),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    )
    study.set_user_attr("owner", "tests")
    study.enqueue_trial({"x": 2.0, "lr": 1e-3, "layers": 1})
    study.optimize(
        objective, n_trials=30, callbacks=[optuna.study.MaxTrialsCallback(25)]
    )
    ran = len(study.trials)
    done = len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
    trial = study.ask()
    trial.suggest_float("x", -10.0, 10.0)
    study.tell(trial, 1.0)
    trial = study.ask({"x": optuna.distributions.FloatDistribution(-10.0, 10.0)})
    frozen = study.tell(trial.number, state=optuna.trial.TrialState.PRUNED)
    complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    frame = study.trials_dataframe()
    best = study.best_trial
    return {
        # Pruning counts differ between the two samplers' draws; the contract
        # is that optimize stops at 25 complete trials or after 30 trials.
        "stopped_by_rule": (done == 25 and ran < 30) or (done < 25 and ran == 30),
        "ask_tell_added": len(study.trials) - ran,
        "states": sorted({t.state.name for t in study.trials}),
        "first_params": study.trials[0].params,
        "best_param_types": {k: type(v).__name__ for k, v in study.best_params.items()},
        "best_rerun": objective(best) == best.value,
        "best_value_le": all(study.best_value <= t.value for t in complete),
        # Optuna's samplers keep internal system attributes; atune has none.
        "columns": [c for c in frame.columns if not c.startswith("system_attrs_")],
        "direction": study.direction.name,
        "user_attrs": study.user_attrs,
        "trial_attrs": best.user_attrs,
        "told_pruned": frozen.state.name,
        "dist_types": sorted(type(d).__name__ for d in best.distributions.values()),
        "finished": all(t.state.is_finished() for t in study.trials),
    }


def test_typical_script_runs_unchanged_and_agrees_with_optuna() -> None:
    ours = typical_script(facade)
    theirs = typical_script(real)
    assert ours == theirs | {
        "first_params": ours["first_params"],
        "states": ours["states"],
    }
    assert ours["first_params"] == {
        "x": 2.0,
        "lr": 1e-3,
        "layers": 1,
        "opt": ours["first_params"]["opt"],
    }
    assert set(ours["states"]) <= {"COMPLETE", "PRUNED"}
    assert ours["stopped_by_rule"] and ours["ask_tell_added"] == 2


def test_report_defers_the_prune_to_should_prune() -> None:
    study = facade.create_study(pruner=facade.pruners.MedianPruner(n_startup_trials=1))
    study.optimize(lambda t: [t.report(0.0, s) for s in range(3)] and 0.0, n_trials=2)
    trial = study.ask()
    after_report = []
    trial.report(100.0, 0)
    after_report.append(trial.should_prune())
    trial.report(101.0, 1)  # Optuna records further reports too
    assert after_report == [True]
    frozen = study.tell(trial, state=facade.trial.TrialState.PRUNED)
    assert frozen.state is facade.trial.TrialState.PRUNED
    assert frozen.intermediate_values == {0: 100.0, 1: 101.0}


def test_objective_errors_fail_fast_and_catch_continues() -> None:
    study = facade.create_study()
    calls = []

    def broken(trial: Any) -> float:
        calls.append(trial.suggest_float("x", 0, 1))
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        study.optimize(broken, n_trials=10)
    assert len(calls) == 1 and study.trials[0].state is facade.trial.TrialState.FAIL
    study.optimize(broken, n_trials=3, catch=RuntimeError)
    assert len(study.trials) == 4
    study.optimize(lambda t: float("nan"), n_trials=1)
    study.optimize(lambda t: None, n_trials=1)  # type: ignore[arg-type, return-value]
    study.optimize(lambda t: [1.0, 2.0], n_trials=1)
    assert [t.state.name for t in study.trials[-3:]] == ["FAIL"] * 3


def test_numpy_results_and_steps_are_accepted_like_optuna() -> None:
    numpy = pytest.importorskip("numpy")
    study = facade.create_study(pruner=facade.pruners.NopPruner())

    def objective(trial: Any) -> Any:
        x = trial.suggest_float("x", 0, 1)
        trial.report(numpy.float32(x), numpy.int64(1))
        return numpy.array(x) if trial.number % 2 else numpy.float64(x)

    study.optimize(objective, n_trials=4)
    assert [t.state.name for t in study.trials] == ["COMPLETE"] * 4
    assert study.trials[1].intermediate_values == {
        1: pytest.approx(study.trials[1].value)
    }
    with pytest.raises(ValueError, match="non-negative"):
        study.ask().report(1.0, -1)


def test_tell_follows_optuna_state_rules() -> None:
    study = facade.create_study()
    trial = study.ask()
    assert study.tell(trial).state.name == "FAIL"
    with pytest.raises(ValueError, match="Cannot tell a FAIL trial"):
        study.tell(trial, 1.0)
    assert study.tell(trial, 1.0, skip_if_finished=True).number == 0
    trial = study.ask()
    with pytest.warns(UserWarning):
        assert study.tell(trial, float("nan")).state.name == "FAIL"
    trial = study.ask()
    with pytest.raises(ValueError, match="No values"):
        study.tell(trial, 1.0, state=facade.trial.TrialState.PRUNED)
    assert study.tell(trial, 2.5).value == 2.5
    with pytest.raises(ValueError, match="not asked"):
        study.tell(99, 1.0)


def test_seeds_follow_optuna_semantics() -> None:
    def first(sampler: Any) -> list[dict[str, Any]]:
        study = facade.create_study(sampler=sampler)
        study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=12)
        return [t.params for t in study.trials]

    assert first(facade.samplers.TPESampler(seed=5)) == first(
        facade.samplers.TPESampler(seed=5)
    )
    assert first(facade.samplers.TPESampler(seed=5)) != first(
        facade.samplers.TPESampler(seed=6)
    )
    assert first(facade.samplers.RandomSampler()) != first(
        facade.samplers.RandomSampler()
    )
    assert first(None) != first(None)
    with pytest.raises(ValueError, match="disagree"):
        facade.create_study(seed=1, sampler=facade.samplers.RandomSampler(seed=2))
    seeded = facade.create_study(seed=3)
    seeded.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=3)
    again = facade.create_study(sampler=facade.samplers.TPESampler(seed=3))
    again.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=3)
    assert [t.params for t in seeded.trials] == [t.params for t in again.trials]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sqlite_url_is_an_atune_file_and_optuna_files_are_left_alone(
    tmp_path: Path,
) -> None:
    url = f"sqlite:///{tmp_path / 'study.db'}"
    study = facade.create_study(study_name="s", storage=url)
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=3)
    with pytest.raises(facade.exceptions.DuplicatedStudyError):
        facade.create_study(study_name="s", storage=url)
    del study
    again = facade.create_study(study_name="s", storage=url, load_if_exists=True)
    again.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)
    assert [t.number for t in again.trials] == list(range(5))
    del again
    loaded = facade.load_study(study_name="s", storage=facade.storages.RDBStorage(url))
    assert len(loaded.trials) == 5 and loaded.study_name == "s"
    del loaded

    assert facade.create_study(storage=facade.storages.InMemoryStorage()).trials == []


def test_an_optuna_database_runs_on_optuna_and_copies_into_atune(
    tmp_path: Path,
) -> None:
    foreign = tmp_path / "optuna.db"
    url = f"sqlite:///{foreign}"
    real.create_study(storage=url, study_name="o").optimize(
        lambda t: t.suggest_float("x", 0, 1), n_trials=2
    )
    before = _sha(foreign)
    facade.set_fallback(False)
    with pytest.raises(NotImplementedError, match="copy_study"):
        facade.load_study(study_name="o", storage=url)
    assert _sha(foreign) == before
    facade.set_fallback(True)
    with pytest.warns(facade.exceptions.OptunaFallbackWarning, match="Optuna"):
        study = facade.load_study(study_name="o", storage=url)
    assert isinstance(study, facade.study.Study) and len(study.trials) == 2
    assert study.trials[0].state == facade.trial.TrialState.COMPLETE
    assert facade.get_all_study_names(url) == ["o"]

    target = f"sqlite:///{tmp_path / 'atune.db'}"
    facade.copy_study(from_study_name="o", from_storage=url, to_storage=target)
    copied = facade.load_study(study_name="o", storage=target)
    assert type(copied) is facade.study.Study
    assert [t.params for t in copied.trials] == [t.params for t in study.trials]
    copied.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=1)
    assert len(copied.trials) == 3


class _UniformSampler(facade.samplers.BaseSampler):
    """A user-written sampler, in Optuna's sampler API."""

    def infer_relative_search_space(self, study: Any, trial: Any) -> dict[str, Any]:
        return {}

    def sample_relative(self, study: Any, trial: Any, space: Any) -> dict[str, Any]:
        return {}

    def sample_independent(
        self, study: Any, trial: Any, name: str, distribution: Any
    ) -> Any:
        return (distribution.low + distribution.high) / 2


NEEDS_OPTUNA = {
    "tpe-gamma": lambda _: dict(
        sampler=facade.samplers.TPESampler(gamma=lambda n: min(n, 2))
    ),
    "nsga-crossover": lambda _: dict(
        sampler=facade.samplers.NSGAIISampler(crossover_prob=0.5)
    ),
    "gp-deterministic": lambda _: dict(
        sampler=facade.samplers.GPSampler(deterministic_objective=True)
    ),
    "custom-sampler": lambda _: dict(sampler=_UniformSampler()),
    "partial-fixed": lambda _: dict(
        sampler=facade.samplers.PartialFixedSampler(
            {"x": 0.5}, facade.samplers.RandomSampler(seed=0)
        )
    ),
    "optuna-sampler": lambda _: dict(sampler=real.samplers.RandomSampler(seed=1)),
    "median-interval": lambda _: dict(
        pruner=facade.pruners.MedianPruner(interval_steps=2)
    ),
    "journal": lambda tmp: dict(
        storage=facade.storages.JournalStorage(
            facade.storages.journal.JournalFileBackend(str(tmp / "journal.log"))
        )
    ),
    "rdb-heartbeat": lambda tmp: dict(
        storage=facade.storages.RDBStorage(
            f"sqlite:///{tmp / 'h.db'}", heartbeat_interval=60, grace_period=120
        )
    ),
    "rdb-engine-kwargs": lambda tmp: dict(
        storage=facade.storages.RDBStorage(
            f"sqlite:///{tmp / 'e.db'}", engine_kwargs={"connect_args": {"timeout": 10}}
        )
    ),
    "rdb-skip-check": lambda tmp: dict(
        storage=facade.storages.RDBStorage(
            f"sqlite:///{tmp / 'c.db'}", skip_compatibility_check=True
        )
    ),
}


def test_rdb_skip_table_creation_is_not_dropped_on_sqlite(tmp_path: Path) -> None:
    """An RDBStorage option atune has no equivalent for needs Optuna, never vanishes."""
    storage = facade.storages.RDBStorage(
        f"sqlite:///{tmp_path / 's.db'}", skip_table_creation=True
    )
    facade.set_fallback(False)
    with pytest.raises(NotImplementedError, match="skip_table_creation"):
        facade.create_study(storage=storage)
    assert not (tmp_path / "s.db").exists()


@pytest.mark.parametrize("build", NEEDS_OPTUNA.values(), ids=NEEDS_OPTUNA.keys())
def test_what_atune_lacks_runs_on_optuna_or_refuses_in_strict_mode(
    build: Any, tmp_path: Path
) -> None:
    with pytest.warns(
        facade.exceptions.OptunaFallbackWarning, match="To stay on atune"
    ):
        study = facade.create_study(**build(tmp_path))
    assert type(study).__name__ == "OptunaStudy"
    assert isinstance(study, facade.study.Study)

    def objective(trial: Any) -> float:
        x = trial.suggest_float("x", 0.0, 1.0)
        trial.report(x, 0)
        if trial.should_prune():
            raise facade.TrialPruned()
        return x + trial.suggest_int("n", 0, 2)

    study.optimize(objective, n_trials=4)
    assert len(study.trials) == 4
    assert {t.state for t in study.trials} <= {
        facade.trial.TrialState.COMPLETE,
        facade.trial.TrialState.PRUNED,
    }
    assert isinstance(study.best_trial, facade.trial.FrozenTrial)
    facade.set_fallback(False)
    assert facade.get_fallback() is False
    with pytest.raises(NotImplementedError, match="fallback is off"):
        facade.create_study(**build(tmp_path))


def test_former_refusals_now_run_on_atune(tmp_path: Path) -> None:
    facade.set_fallback(False)
    study = facade.create_study()
    study.enqueue_trial({"x": 0.25}, user_attrs={"source": "default"})
    with pytest.warns(UserWarning, match="system attributes"):
        study.set_system_attr("a", 1)
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)
    assert study.trials[0].params == {"x": 0.25}
    assert study.trials[0].user_attrs == {"source": "default"}
    assert study.user_attrs == {"a": 1}

    url = f"sqlite:///{tmp_path / 'gone.db'}"
    facade.create_study(study_name="gone", storage=url)
    with pytest.raises(KeyError):
        facade.delete_study(study_name="other", storage=url)
    facade.delete_study(study_name="gone", storage=url)
    assert not (tmp_path / "gone.db").exists()
    assert facade.get_all_study_names(url) == []


def _curve_objective(trial: Any) -> float:
    x = trial.suggest_float("x", 0.0, 1.0)
    for step in range(1, 28):
        trial.report(x * 100 + step, step)
        if trial.should_prune():
            raise facade.TrialPruned()
    return x


@pytest.mark.parametrize(
    "pruner",
    [
        facade.pruners.SuccessiveHalvingPruner(min_resource=1, reduction_factor=3),
        facade.pruners.HyperbandPruner(min_resource=1, max_resource=27),
        facade.pruners.PercentilePruner(25.0, n_startup_trials=3),
        facade.pruners.PatientPruner(
            facade.pruners.MedianPruner(n_startup_trials=3), patience=0
        ),
        facade.pruners.WilcoxonPruner(p_threshold=0.1),
        atune.schedulers.Median(n_startup_trials=3),
        facade.pruners.SuccessiveHalvingPruner(),
        facade.pruners.HyperbandPruner(),
        facade.pruners.ThresholdPruner(upper=60.0),
    ],
    ids=[
        "sha",
        "hyperband",
        "percentile",
        "patient",
        "wilcoxon",
        "native",
        "sha-auto",
        "hyperband-auto",
        "threshold",
    ],
)
def test_pruners_prune(pruner: Any) -> None:
    study = facade.create_study(
        pruner=pruner, sampler=facade.samplers.RandomSampler(seed=4)
    )
    study.optimize(_curve_objective, n_trials=40)
    states = {t.state.name for t in study.trials}
    if isinstance(pruner, facade.pruners.WilcoxonPruner):
        assert states <= {"COMPLETE", "PRUNED"}
    else:
        assert "PRUNED" in states and "COMPLETE" in states
    nop = facade.create_study(pruner=facade.pruners.NopPruner())
    nop.optimize(_curve_objective, n_trials=10)
    assert {t.state.name for t in nop.trials} == {"COMPLETE"}


class _AfterTwoComplete(facade.pruners.BasePruner):
    """A user-written pruner, in Optuna's pruner API."""

    def prune(self, study: Any, trial: Any) -> bool:
        done = study.get_trials(states=(facade.trial.TrialState.COMPLETE,))
        return len(done) >= 2 and trial.last_step is not None and trial.last_step >= 3


def test_python_pruners_run_on_atune() -> None:
    facade.set_fallback(False)
    study = facade.create_study(pruner=_AfterTwoComplete())
    study.optimize(_curve_objective, n_trials=5)
    assert [t.state.name for t in study.trials] == ["COMPLETE"] * 2 + ["PRUNED"] * 3
    assert all(max(t.intermediate_values) == 3 for t in study.trials[2:])


def test_auto_resources_resolve_after_the_first_complete_trial() -> None:
    pruner = facade.pruners.HyperbandPruner()
    study = facade.create_study(pruner=pruner)
    study.optimize(_curve_objective, n_trials=3)
    assert pruner._max_resource == 28


def test_joint_samplers_infer_a_memory_space_and_warn_for_files(
    tmp_path: Path,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inferred = facade.create_study(sampler=facade.samplers.CmaEsSampler(seed=1))
    inferred.optimize(
        lambda t: t.suggest_float("x", -5.0, 5.0) ** 2
        + t.suggest_float("y", -5.0, 5.0) ** 2,
        n_trials=60,
    )
    assert inferred.best_value < 0.5 and len(inferred.trials) == 60
    with pytest.warns(UserWarning, match="search_space"):
        facade.create_study(
            sampler=facade.samplers.CmaEsSampler(seed=1),
            storage=f"sqlite:///{tmp_path / 'cma.db'}",
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        facade.create_study(
            sampler=facade.samplers.CmaEsSampler(warn_independent_sampling=False)
        )
        space = {
            "x": facade.distributions.FloatDistribution(-5.0, 5.0),
            "y": real.distributions.FloatDistribution(-5.0, 5.0),
        }
        study = facade.create_study(
            sampler=facade.samplers.CmaEsSampler(seed=1), search_space=space
        )
    study.optimize(
        lambda t: t.suggest_float("x", -5.0, 5.0) ** 2
        + t.suggest_float("y", -5.0, 5.0) ** 2,
        n_trials=60,
    )
    assert study.best_value < 0.5
    multi = facade.create_study(
        directions=["minimize", "minimize"],
        sampler=facade.samplers.NSGAIISampler(seed=1, population_size=8),
        search_space={"x": facade.distributions.FloatDistribution(0.0, 1.0)},
    )
    multi.optimize(
        lambda t: (t.suggest_float("x", 0.0, 1.0), 1 - t.params["x"]), n_trials=24
    )
    assert len(multi.best_trials) > 1


def test_constraints_func_is_recorded() -> None:
    sampler = facade.samplers.TPESampler(
        seed=1, constraints_func=lambda trial: [trial.params["x"] - 0.5, -1.0]
    )
    study = facade.create_study(sampler=sampler)
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=15)
    for trial in study.trials:
        assert trial.system_attrs["constraints"] == [trial.params["x"] - 0.5, -1.0]
    assert study.best_trial.params["x"] <= 0.5


def test_frozen_trials_and_history() -> None:
    created = facade.create_trial(
        params={"x": 0.25, "c": "b"},
        distributions={
            "x": facade.distributions.FloatDistribution(0.0, 1.0),
            "c": facade.distributions.CategoricalDistribution(["a", "b"]),
        },
        value=0.25,
        user_attrs={"source": "prior"},
        system_attrs={"constraints": [-1.0]},
    )
    study = facade.create_study()
    study.add_trials([created])
    frozen = study.trials[0]
    assert frozen.params == {"x": 0.25, "c": "b"}
    assert frozen.distributions["c"] == facade.distributions.CategoricalDistribution(
        ("a", "b")
    )
    assert frozen.system_attrs == {"constraints": [-1.0]}
    assert frozen.datetime_start is not None and frozen.datetime_start.tzinfo is None
    assert frozen.suggest_float("x", 0.0, 1.0) == 0.25 and not frozen.should_prune()
    multi = facade.create_study(directions=["minimize", "maximize"])
    multi.optimize(lambda t: (1.0, 2.0), n_trials=1)
    with pytest.raises(RuntimeError):
        multi.trials[0].value
    with pytest.raises(RuntimeError):
        multi.direction
    with pytest.raises(ValueError, match="No trials are completed yet"):
        facade.create_study().best_value


def test_dataframe_columns_match_optuna() -> None:
    def build(
        optuna: Any, metric_names: list[str] | None, directions: list[str]
    ) -> list[str]:
        study = optuna.create_study(directions=directions)
        if metric_names is not None:
            study.set_metric_names(metric_names)

        def objective(trial: Any) -> Any:
            trial.set_user_attr("u", 1)
            values = [trial.suggest_float("b", 0, 1), trial.suggest_int("a", 0, 3)]
            return values[0] if len(directions) == 1 else values[: len(directions)]

        study.optimize(objective, n_trials=2)
        frames = [study.trials_dataframe(), study.trials_dataframe(multi_index=True)]
        return [list(map(str, frame.columns)) for frame in frames]

    for names, directions in [
        (None, ["minimize"]),
        (["loss"], ["minimize"]),
        (None, ["minimize", "maximize"]),
        (["loss", "acc"], ["minimize", "maximize"]),
    ]:
        assert build(facade, names, directions) == build(real, names, directions), (
            names,
            directions,
        )


def test_delegated_tools_use_a_snapshot() -> None:
    study = facade.create_study(sampler=facade.samplers.RandomSampler(seed=2))
    study.optimize(
        lambda t: t.suggest_float("x", 0, 1) + 0.01 * t.suggest_float("y", 0, 1),
        n_trials=20,
    )
    snapshot = facade.to_optuna_study(study)
    assert isinstance(snapshot, real.Study) and len(snapshot.trials) == 20
    figure = facade.visualization.plot_optimization_history(study)
    assert type(figure).__name__ == "Figure"
    ours = facade.importance.get_param_importances(study)
    assert list(ours) == ["x", "y"] and math.isclose(sum(ours.values()), 1.0)
    assert list(facade.importance.get_param_importances(study, params=["y"])) == ["y"]
    theirs = facade.importance.get_param_importances(
        study, evaluator=facade.importance.FanovaImportanceEvaluator(seed=0)
    )
    assert list(theirs)[0] == "x"


def test_atune_extras_stay_reachable() -> None:
    study = facade.create_study(seed=4, n_seeds=2, metric_names=["loss"])
    seeds = []

    def objective(trial: Any) -> float:
        seeds.append(trial.replicate_seed)
        return trial.suggest_float("x", 0, 1)

    study.optimize(objective, n_trials=2)
    assert len(seeds) == 4 and study.metric_names == ["loss"]
    assert isinstance(study.param_importance(), dict)
    fresh = facade.create_study()
    fresh.set_metric_names(["loss"])
    assert fresh.metric_names == ["loss"]


def test_several_trials_can_be_open_at_once() -> None:
    study = facade.create_study(sampler=facade.samplers.TPESampler(seed=1))
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)
    first = study.ask()
    first.suggest_float("x", 0, 1)
    first.report(0.5, 0)
    first.set_user_attr("batch", 0)
    batch = [first] + [study.ask() for _ in range(3)]
    assert [t.number for t in batch] == [2, 3, 4, 5]
    for trial in reversed(batch):
        study.tell(trial, trial.suggest_float("x", 0, 1))
    assert [t.state.name for t in study.trials] == ["COMPLETE"] * 6
    assert study.trials[2].intermediate_values == {0: 0.5}
    assert study.trials[2].user_attrs == {"batch": 0}
    assert study.trials[2].params == batch[0].params


def test_enqueued_choices_need_not_be_seen_before() -> None:
    study = facade.create_study(sampler=facade.samplers.TPESampler(seed=2))
    study.enqueue_trial({"opt": "sgd", "lr": 0.01}, user_attrs={"src": "default"})

    def objective(trial: Any) -> float:
        lr = trial.suggest_float("lr", 1e-4, 1.0, log=True)
        return lr + (trial.suggest_categorical("opt", ["adam", "sgd"]) == "sgd")

    study.optimize(objective, n_trials=4)
    first = study.trials[0]
    assert first.params == {"lr": 0.01, "opt": "sgd"}
    assert first.user_attrs == {"src": "default"}
    assert first.distributions["opt"] == real.distributions.CategoricalDistribution(
        ("adam", "sgd")
    )
    assert [t.number for t in study.trials] == [0, 1, 2, 3]


def test_in_memory_storage_holds_named_studies() -> None:
    storage = facade.storages.InMemoryStorage()
    a = facade.create_study(study_name="a", storage=storage)
    a.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)
    facade.create_study(study_name="b", storage=storage, direction="maximize")
    assert sorted(facade.get_all_study_names(storage)) == ["a", "b"]
    assert facade.load_study(study_name="a", storage=storage).trials == a.trials
    summaries = {s.study_name: s for s in facade.get_all_study_summaries(storage)}
    assert summaries["a"].n_trials == 2 and summaries["a"].best_trial is not None
    assert summaries["b"].direction == facade.study.StudyDirection.MAXIMIZE
    facade.delete_study(study_name="a", storage=storage)
    assert facade.get_all_study_names(storage) == ["b"]
    assert facade.create_study().study_name.startswith("no-name-")


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_a_duplicate_in_memory_name_is_refused_or_loaded(optuna: Any) -> None:
    storage = optuna.storages.InMemoryStorage()
    first = optuna.create_study(study_name="a", storage=storage)
    first.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=1)
    with pytest.raises(optuna.exceptions.DuplicatedStudyError, match="'a' already"):
        optuna.create_study(study_name="a", storage=storage)
    again = optuna.create_study(study_name="a", storage=storage, load_if_exists=True)
    assert [t.params for t in again.trials] == [t.params for t in first.trials]


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_loading_from_in_memory_storage_needs_a_known_name(optuna: Any) -> None:
    storage = optuna.storages.InMemoryStorage()
    optuna.create_study(study_name="a", storage=storage)
    assert optuna.load_study(study_name=None, storage=storage).study_name == "a"
    optuna.create_study(study_name="b", storage=storage)
    with pytest.raises(ValueError):
        optuna.load_study(study_name=None, storage=storage)
    with pytest.raises(KeyError):
        optuna.load_study(study_name="missing", storage=storage)


def _pruned_when_told(optuna: Any) -> Any:
    def objective(trial: Any) -> float:
        trial.report(1.0, 0)
        if trial.should_prune():
            raise optuna.TrialPruned()
        return trial.suggest_float("x", 0, 1)

    return objective


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_loading_from_in_memory_storage_swaps_sampler_and_pruner(optuna: Any) -> None:
    storage = optuna.storages.InMemoryStorage()
    first = optuna.create_study(study_name="s", storage=storage)
    first.optimize(_pruned_when_told(optuna), n_trials=1)
    sampler = optuna.samplers.RandomSampler(seed=3)
    pruner = optuna.pruners.ThresholdPruner(upper=0.5)
    loaded = optuna.load_study(study_name="s", storage=storage, sampler=sampler)
    assert loaded.sampler is sampler
    loaded = optuna.load_study(study_name="s", storage=storage, pruner=pruner)
    assert loaded.pruner is pruner
    loaded.optimize(_pruned_when_told(optuna), n_trials=1)
    assert [t.state.name for t in loaded.trials] == ["COMPLETE", "PRUNED"]


def test_loading_an_in_memory_study_with_open_trials_keeps_its_sampler() -> None:
    storage = facade.storages.InMemoryStorage()
    study = facade.create_study(study_name="s", storage=storage)
    original = study.sampler
    open_trial = study.ask()
    with pytest.raises(RuntimeError, match="tell the open trials"):
        facade.load_study(
            study_name="s", storage=storage, sampler=facade.samplers.RandomSampler()
        )
    assert study.sampler is original
    study.tell(open_trial, 0.0)
    replacement = facade.samplers.RandomSampler(seed=1)
    reloaded = facade.load_study(study_name="s", storage=storage, sampler=replacement)
    assert reloaded.sampler is replacement


def test_optuna_errors_on_the_fallback_arrive_as_facade_types() -> None:
    storage = real.storages.InMemoryStorage()
    facade.create_study(study_name="a", storage=storage)
    with pytest.raises(facade.exceptions.DuplicatedStudyError) as duplicate:
        facade.create_study(study_name="a", storage=storage)
    assert isinstance(duplicate.value.__cause__, real.exceptions.DuplicatedStudyError)
    assert duplicate.value.args == duplicate.value.__cause__.args


def test_translated_errors_maps_each_kind_of_optuna_error() -> None:
    from atune.optuna import _fallback

    class OptunaOnly(real.exceptions.OptunaError):
        pass

    with pytest.raises(facade.TrialPruned) as pruned:
        with _fallback.translated_errors():
            raise real.TrialPruned("step 3")
    assert pruned.value.args == ("step 3",)
    with pytest.raises(
        facade.exceptions.OptunaError, match="^only on optuna$"
    ) as other:
        with _fallback.translated_errors():
            raise OptunaOnly("only on optuna")
    assert not isinstance(other.value, real.exceptions.OptunaError)
    assert isinstance(other.value.__cause__, OptunaOnly)
    with pytest.raises(KeyError) as plain:
        with _fallback.translated_errors():
            raise KeyError("untouched")
    assert plain.value.__cause__ is None


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(lambda numpy: numpy.array([1.0, 2.0]), id="1-d array"),
        pytest.param(lambda numpy: (v for v in (1.0, 2.0)), id="generator"),
        pytest.param(lambda numpy: {1.0, 2.0}, id="set"),
        pytest.param(lambda numpy: object(), id="object"),
    ],
)
def test_a_result_optuna_fails_also_fails_on_the_facade(result: Any) -> None:
    """only a sequence carries one value per objective, as in Optuna."""
    numpy = pytest.importorskip("numpy")
    states = {}
    for optuna in (real, facade):
        study = optuna.create_study(directions=["minimize", "minimize"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            study.optimize(lambda t: result(numpy), n_trials=1)
        trial = study.trials[0]
        states[optuna.__name__] = (trial.state.name, trial.values)
    assert states["atune.optuna"] == states["optuna"] == ("FAIL", None)


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
@pytest.mark.parametrize(
    ("outcome", "state"),
    [("prune", "PRUNED"), ("caught", "FAIL"), ("complete", "COMPLETE")],
)
def test_an_enqueued_new_categorical_finishes_like_optuna(
    optuna: Any, outcome: str, state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    detached = []
    if optuna is facade:
        from atune.optuna.study import Study

        run = Study._run_detached
        monkeypatch.setattr(
            Study,
            "_run_detached",
            lambda self, *args: detached.append(1) or run(self, *args),
        )
    sampler = optuna.samplers.TPESampler(seed=0, constraints_func=lambda t: (0.5,))
    study = optuna.create_study(sampler=sampler)
    study.enqueue_trial({"opt": "sgd"})
    seen = []

    def objective(trial: Any) -> float:
        trial.suggest_categorical("opt", ["adam", "sgd"])
        if outcome == "prune":
            raise optuna.TrialPruned()
        if outcome == "caught":
            raise ValueError("caught")
        return 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study.optimize(
            objective,
            n_trials=1,
            catch=(ValueError,),
            callbacks=[lambda s, t: seen.append(t.state.name)],
            gc_after_trial=True,
        )
    (trial,) = study.trials
    assert (trial.state.name, trial.params, seen) == (state, {"opt": "sgd"}, [state])
    if state == "COMPLETE":
        assert trial.value == 1.0
        assert list(trial.system_attrs["constraints"]) == [0.5]
    assert detached == ([1] if optuna is facade else [])


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_an_uncaught_error_in_an_enqueued_new_categorical_is_raised(
    optuna: Any,
) -> None:
    study = optuna.create_study()
    study.enqueue_trial({"opt": "sgd"})
    seen = []

    def objective(trial: Any) -> float:
        trial.suggest_categorical("opt", ["adam", "sgd"])
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        study.optimize(objective, n_trials=1, callbacks=[lambda s, t: seen.append(t)])
    assert [t.state.name for t in study.trials] == ["FAIL"]
    assert seen == []


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_categorical_internal_repr_is_the_choice_index(optuna: Any) -> None:
    distribution = optuna.distributions.CategoricalDistribution(("a", 2, None))
    assert [distribution.to_internal_repr(v) for v in ("a", 2, None)] == [0, 1, 2]
    with pytest.raises(ValueError, match="'b' not in"):
        distribution.to_internal_repr("b")


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_a_nan_categorical_choice_maps_to_its_index(optuna: Any) -> None:
    """a NaN choice is found by index, as Optuna 5.0.0 finds it."""
    distribution = optuna.distributions.CategoricalDistribution(("a", math.nan, 2))
    assert distribution.to_internal_repr(math.nan) == 1
    assert distribution.to_internal_repr(2) == 2


def test_true_and_one_stay_distinct_categorical_choices() -> None:
    """Optuna's documented True/1 conflation is not mirrored."""
    distribution = facade.distributions.CategoricalDistribution((1, True))
    assert [distribution.to_internal_repr(v) for v in (1, True)] == [0, 1]


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_a_created_pruned_trial_keeps_its_explicit_values(optuna: Any) -> None:
    """``create_trial(state=PRUNED, value=...)`` keeps the value, and a
    study the trial is added to reports it."""
    frozen = optuna.trial.create_trial(
        state=optuna.trial.TrialState.PRUNED,
        value=2.5,
        params={"x": 0.5},
        distributions={"x": optuna.distributions.FloatDistribution(0, 1)},
        intermediate_values={1: 4.0},
    )
    assert (frozen.state.name, frozen.values) == ("PRUNED", [2.5])
    study = optuna.create_study()
    study.add_trial(frozen)
    assert [(t.state.name, t.values) for t in study.trials] == [("PRUNED", [2.5])]


def test_native_create_trial_keeps_pruned_values_and_refuses_failed_ones() -> None:
    """ in the native binding: explicit pruned values are kept with the
    complete-trial checks; a failed trial still carries none."""
    pruned = atune.create_trial(state="pruned", values=[1.0, 2.0])
    assert (pruned.state, pruned.values) == (atune.TrialState.PRUNED, [1.0, 2.0])
    for values in ([], [math.nan]):
        with pytest.raises(atune.AtuneError, match="nonempty, non-NaN"):
            atune.create_trial(state="pruned", values=values)
    with pytest.raises(atune.AtuneError, match="failed trials cannot carry"):
        atune.create_trial(state="failed", value=1.0)


def test_optuna_classes_count_as_facade_subclasses() -> None:
    assert issubclass(real.samplers.TPESampler, facade.samplers.BaseSampler)
    assert issubclass(real.pruners.MedianPruner, facade.pruners.BasePruner)
    assert not issubclass(real.pruners.MedianPruner, facade.samplers.BaseSampler)
    assert not issubclass(int, facade.samplers.BaseSampler)

    class Mine(facade.samplers.RandomSampler):
        pass

    assert not issubclass(real.samplers.RandomSampler, Mine)
    assert issubclass(Mine, facade.samplers.BaseSampler)


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_the_progress_bar_reports_the_best_trial(
    optuna: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    study = optuna.create_study()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study.optimize(
            lambda t: t.suggest_float("x", 0, 1), n_trials=3, show_progress_bar=True
        )
    err = capsys.readouterr().err
    assert "3/3" in err
    assert f"Best trial: {study.best_trial.number}." in err


def test_the_progress_bar_without_a_best_trial_shows_progress_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing(trial: Any) -> float:
        raise ValueError("no value")

    for directions in (["minimize"], ["minimize", "maximize"]):
        study = facade.create_study(directions=directions)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            study.optimize(
                failing, n_trials=2, catch=(ValueError,), show_progress_bar=True
            )
            if len(directions) == 2:
                study.optimize(lambda t: (1.0, 2.0), n_trials=1, show_progress_bar=True)
        err = capsys.readouterr().err
        assert "2/2" in err and "Best trial" not in err


def test_the_progress_bar_without_tqdm_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tqdm", None)
    study = facade.create_study()
    with pytest.warns(UserWarning, match="show_progress_bar needs tqdm"):
        study.optimize(lambda t: 0.0, n_trials=1, show_progress_bar=True)
    assert len(study.trials) == 1


@pytest.mark.parametrize("n_jobs", [2, -1])
def test_callbacks_run_the_study_on_one_worker(n_jobs: int) -> None:
    import os

    workers = 2 if n_jobs == 2 else os.cpu_count() or 1
    study = facade.create_study()
    seen: list[int] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        study.optimize(
            lambda t: t.suggest_float("x", 0, 1),
            n_trials=3,
            n_jobs=n_jobs,
            callbacks=[lambda s, t: seen.append(t.number)],
        )
    messages = [str(w.message) for w in caught if w.category is UserWarning]
    expected = f"this study runs with n_jobs=1 instead of {workers}"
    assert any(expected in m for m in messages) == (workers > 1)
    assert all(w.filename == __file__ for w in caught if expected in str(w.message))
    assert seen == [0, 1, 2]


def test_a_stored_joint_sampler_study_without_a_space_warns_at_the_caller(
    tmp_path: Path,
) -> None:
    def sampler() -> Any:
        return facade.samplers.CmaEsSampler(seed=0)

    with pytest.warns(UserWarning, match="models a fixed search space") as record:
        facade.create_study(storage=f"sqlite:///{tmp_path / 'a.db'}", sampler=sampler())
    assert [w.filename for w in record] == [__file__]
    space = {"x": facade.distributions.FloatDistribution(0, 1)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        facade.create_study(sampler=sampler())
        facade.create_study(
            storage=f"sqlite:///{tmp_path / 'b.db'}",
            sampler=sampler(),
            search_space=space,
        )


@pytest.mark.parametrize("values", [math.nan, [1.0, 2.0], "x"])
def test_telling_invalid_values_fails_the_trial_with_a_warning_at_the_caller(
    values: Any,
) -> None:
    study = facade.create_study()
    trial = study.ask()
    with pytest.warns(UserWarning, match="invalid values") as record:
        frozen = study.tell(trial, values)
    assert [w.filename for w in record] == [__file__]
    assert (frozen.state.name, frozen.values) == ("FAIL", None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"lower": "a"},
        {"upper": [1]},
        {"lower": 2, "upper": 1},
        {"lower": 0, "n_warmup_steps": -1},
        {"lower": 0, "interval_steps": 0},
    ],
)
def test_threshold_pruner_refuses_what_optuna_refuses(kwargs: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)) as expected:
        real.pruners.ThresholdPruner(**kwargs)
    with pytest.raises((TypeError, ValueError)) as actual:
        facade.pruners.ThresholdPruner(**kwargs)
    assert (type(actual.value), str(actual.value)) == (
        type(expected.value),
        str(expected.value),
    )


def test_create_trial_records_only_what_atune_can_hold() -> None:
    distributions = {"x": facade.distributions.FloatDistribution(0, 1)}
    with pytest.warns(UserWarning, match=r"\['other'\] are not recorded") as record:
        frozen = facade.trial.create_trial(
            params={"x": 0.5},
            distributions=distributions,
            value=1.0,
            system_attrs={"other": 1, "constraints": [0.5, -1]},
        )
    assert [w.filename for w in record] == [__file__]
    assert frozen.system_attrs == {"constraints": [0.5, -1.0]}
    with pytest.raises(ValueError, match="not both"):
        facade.trial.create_trial(
            value=1.0, constraints={"0": 1.0}, system_attrs={"constraints": [1.0]}
        )
    for kwargs in ({"value": math.nan}, {"values": [1.0, math.nan]}):
        with pytest.raises(ValueError, match="must not be NaN"):
            facade.trial.create_trial(**kwargs)
    failed = facade.trial.create_trial(state=facade.trial.TrialState.FAIL, value=1.0)
    assert (failed.state.name, failed.values) == ("FAIL", None)


@pytest.mark.parametrize("optuna", [real, facade], ids=["optuna", "facade"])
def test_deleting_a_study_that_is_not_there_raises_key_error(
    optuna: Any, tmp_path: Path
) -> None:
    memory = optuna.storages.InMemoryStorage()
    optuna.create_study(study_name="a", storage=memory)
    url = f"sqlite:///{tmp_path / 'one.db'}"
    optuna.create_study(study_name="a", storage=url)
    for storage in (memory, url, f"sqlite:///{tmp_path / 'absent.db'}"):
        with pytest.raises(KeyError):
            optuna.delete_study(study_name="b", storage=storage)
    assert optuna.load_study(study_name="a", storage=url).study_name == "a"
    assert optuna.get_all_study_names(memory) == ["a"]


def test_deleting_a_journal_study_removes_its_side_directory(tmp_path: Path) -> None:
    path = tmp_path / "study.atj"
    study = facade.create_study(study_name="j", storage=str(path))
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)
    del study
    assert path.exists()
    facade.delete_study(study_name="j", storage=str(path))
    assert sorted(tmp_path.iterdir()) == []
    with pytest.raises(KeyError):
        facade.delete_study(study_name="j", storage=str(path))


@pytest.mark.parametrize("to_optuna", [False, True], ids=["to-atune", "to-optuna"])
def test_copy_study_keeps_metric_names_and_skips_running_trials(
    to_optuna: bool, tmp_path: Path
) -> None:
    source = facade.storages.InMemoryStorage()
    study = facade.create_study(
        study_name="s", storage=source, directions=["minimize", "maximize"]
    )
    study.set_metric_names(["loss", "acc"])
    study.set_user_attr("owner", "me")
    study.optimize(lambda t: (t.suggest_float("x", 0, 1), 1.0), n_trials=2)
    study.ask()
    target = (
        real.storages.InMemoryStorage()
        if to_optuna
        else f"sqlite:///{tmp_path / 'copy.db'}"
    )
    with pytest.warns(UserWarning, match="skipped 1 running trial") as record:
        facade.copy_study(
            from_study_name="s",
            from_storage=source,
            to_storage=target,
            to_study_name="c",
        )
    assert [w.filename for w in record if "skipped" in str(w.message)] == [__file__]
    copied = facade.load_study(study_name="c", storage=target)
    assert copied.metric_names == ["loss", "acc"]
    assert copied.user_attrs == {"owner": "me"}
    assert [t.values for t in copied.trials] == [t.values for t in study.trials[:2]]


def test_facade_and_optuna_objects_interoperate() -> None:
    assert facade.trial.TrialState.COMPLETE == real.trial.TrialState.COMPLETE
    assert facade.study.StudyDirection.MAXIMIZE == real.study.StudyDirection.MAXIMIZE
    assert isinstance(real.samplers.TPESampler(), facade.samplers.BaseSampler)
    assert isinstance(
        real.distributions.IntDistribution(0, 3), facade.distributions.BaseDistribution
    )
    assert real.distributions.IntDistribution(0, 3) == (
        facade.distributions.IntDistribution(0, 3)
    )

    def objective(trial: Any) -> float:
        x = trial.suggest_float("x", 0, 1)
        if trial.number == 1:
            raise real.TrialPruned()  # as an Optuna integration callback raises it
        return x

    study = facade.create_study()
    study.optimize(objective, n_trials=3)
    assert [t.state.name for t in study.trials] == ["COMPLETE", "PRUNED", "COMPLETE"]
    frozen = real.trial.create_trial(
        params={"x": 0.5},
        distributions={"x": real.distributions.FloatDistribution(0, 1)},
        value=0.5,
    )
    study.add_trial(frozen)
    assert study.trials[-1].params == {"x": 0.5}


def test_detached_trials_told_out_of_order_keep_numbers_consistent() -> None:
    study = facade.create_study()
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)
    study.enqueue_trial({"opt": "sgd"})
    study.enqueue_trial({"opt": "adam"})
    first, second, third = study.ask(), study.ask(), study.ask()
    for trial in (first, second, third):
        trial.suggest_categorical("opt", ["adam", "sgd"])
        trial.suggest_float("x", 0, 1)
    study.tell(second, 1.0)
    study.tell(third.number, 2.0)
    study.tell(first, 3.0)
    for trial, value in ((first, 3.0), (second, 1.0), (third, 2.0)):
        record = study.trials[trial.number]
        assert record.value == value and record.params == trial.params
    assert [t.params.get("opt") for t in (first, second)] == ["sgd", "adam"]
    assert study.ask().number == 5


def test_a_moved_study_still_resolves_its_space_and_metric_names() -> None:
    study = facade.create_study(sampler=facade.samplers.CmaEsSampler(seed=1))

    def objective(trial: Any) -> float:
        return (
            trial.suggest_float("x", -1, 1) ** 2 + trial.suggest_float("y", -1, 1) ** 2
        )

    batch = [study.ask() for _ in range(3)]
    for trial in batch:
        study.tell(trial, objective(trial))
    study.optimize(objective, n_trials=30)
    assert len(study.trials) == 33 and study.best_value < 0.05
    study.set_metric_names(["loss"])
    assert study.metric_names == ["loss"] and len(study.trials) == 33


def test_metric_names_can_be_set_on_any_study(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'named.db'}"
    study = facade.create_study(
        study_name="named", storage=url, directions=["minimize", "maximize"]
    )
    study.set_user_attr("owner", "tests")
    study.set_metric_names(["loss", "accuracy"])
    study.optimize(lambda t: (t.suggest_float("x", 0, 1), 1.0), n_trials=2)
    del study
    loaded = facade.load_study(study_name="named", storage=url)
    assert loaded.metric_names == ["loss", "accuracy"]
    assert loaded.user_attrs == {"owner": "tests"}
    pytest.importorskip("pandas")
    columns = list(loaded.trials_dataframe().columns)
    assert "values_loss" in columns and "values_accuracy" in columns
    live = facade.create_study()
    trial = live.ask()
    live.set_metric_names(["loss"])
    live.tell(trial, 1.0)
    assert live.metric_names == ["loss"] and live.user_attrs == {}


@pytest.mark.parametrize(
    ("kind", "args"),
    [
        ("IntDistribution", (0, 10, False, 3)),
        ("IntDistribution", (1, 7, False, 2)),
        ("FloatDistribution", (0.0, 1.0, False, 0.3)),
        ("FloatDistribution", (0.5, 2.0, False, 0.5)),
        ("IntDistribution", (1, 10, False, 4)),
        ("IntDistribution", (-5, 4, False, 3)),
        ("FloatDistribution", (0.25, 1.0, False, 0.3)),
        ("FloatDistribution", (-1.0, 0.5, False, 0.4)),
        ("FloatDistribution", (0.1, 0.7, False, 0.3)),
    ],
)
def test_stepped_distributions_match_optuna(kind: str, args: tuple) -> None:
    """A stepped range Optuna trims to its last step is trimmed, with the same
    warning, and only on-step values are contained."""
    with warnings.catch_warnings(record=True) as real_warned:
        warnings.simplefilter("always")
        expected = getattr(real.distributions, kind)(*args)
    with warnings.catch_warnings(record=True) as facade_warned:
        warnings.simplefilter("always")
        actual = getattr(facade.distributions, kind)(*args)
    assert actual.high == expected.high
    assert actual == expected
    assert [str(w.message) for w in facade_warned] == [
        str(w.message) for w in real_warned
    ]
    low, step = args[0], args[3]
    probes = [
        low + step * k / 2 for k in range(-1, 2 * int((args[1] - low) / step) + 4)
    ]
    for value in probes:
        assert actual._contains(value) == expected._contains(value), value


def test_the_submodule_finder_declines_names_optuna_lacks() -> None:
    finder = next(f for f in sys.meta_path if type(f).__name__ == "_OptunaSubmodules")
    assert finder.find_spec("atune.optuna.artifacts", None) is not None
    assert finder.find_spec("atune.optuna.no_such_module", None) is None
    # ``optuna.version`` is a module, not a package: nothing can sit below it.
    assert finder.find_spec("atune.optuna.version.below", None) is None
    assert finder.find_spec("elsewhere.version", None) is None


@pytest.mark.parametrize(
    ("kind", "args", "value"),
    [
        ("FloatDistribution", (1.0, 2.0, True), 0),
        ("FloatDistribution", (1.0, 2.0, True), -1.5),
        ("FloatDistribution", (0.0, 1.0), math.nan),
        ("FloatDistribution", (0.0, 1.0), "x"),
        ("FloatDistribution", (0.0, 1.0), None),
        ("IntDistribution", (1, 8, True), 0),
        ("IntDistribution", (0, 8), math.nan),
        ("IntDistribution", (0, 8), "x"),
    ],
)
def test_numeric_internal_repr_rejects_what_optuna_rejects(
    kind: str, args: tuple, value: Any
) -> None:
    with pytest.raises(ValueError) as expected:
        getattr(real.distributions, kind)(*args).to_internal_repr(value)
    with pytest.raises(ValueError) as actual:
        getattr(facade.distributions, kind)(*args).to_internal_repr(value)
    assert str(actual.value) == str(expected.value)
    assert getattr(facade.distributions, kind)(*args).to_internal_repr(1) == 1.0


def test_logging_switches_reach_real_optuna() -> None:
    """Handler and propagation switches apply to Optuna's logger, which logs
    whenever plots or importance delegate to Optuna."""
    import logging as std_logging

    root = std_logging.getLogger("optuna")
    try:
        facade.logging.disable_default_handler()
        assert real.logging._default_handler not in root.handlers
        facade.logging.enable_default_handler()
        assert real.logging._default_handler in root.handlers
        facade.logging.enable_propagation()
        assert root.propagate
        facade.logging.disable_propagation()
        assert not root.propagate
    finally:
        real.logging.enable_default_handler()
        real.logging.disable_propagation()


SINGLE_CASES = [
    ("FloatDistribution", (1.0, 1.0)),
    ("FloatDistribution", (0.0, 1.0)),
    ("FloatDistribution", (1.0, 1.0, False, 0.5)),
    ("FloatDistribution", (0.0, 0.2, False, 0.3)),
    ("FloatDistribution", (0.0, 0.6, False, 0.3)),
    ("FloatDistribution", (0.0, 0.3, False, 0.3)),
    ("FloatDistribution", (0.2, 0.4, False, 0.3)),
    ("IntDistribution", (3, 3)),
    ("IntDistribution", (1, 9, True)),
    ("IntDistribution", (2, 2, True)),
    ("IntDistribution", (0, 2, False, 3)),
    ("IntDistribution", (0, 6, False, 3)),
    ("IntDistribution", (0, 3, False, 3)),
    ("IntDistribution", (4, 6, False, 3)),
]


@pytest.mark.parametrize(("kind", "args"), SINGLE_CASES)
def test_single_matches_optuna(kind: str, args: tuple) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = getattr(real.distributions, kind)(*args).single()
        assert getattr(facade.distributions, kind)(*args).single() == expected


@pytest.mark.parametrize(
    ("kind", "args"),
    [
        ("FloatDistribution", (0.0, 1.0, True, 0.1)),
        ("FloatDistribution", (2.0, 1.0)),
        ("FloatDistribution", (0.0, 1.0, True)),
        ("FloatDistribution", (0.0, 1.0, False, 0.0)),
        ("IntDistribution", (1, 8, True, 2)),
        ("IntDistribution", (2, 1)),
        ("IntDistribution", (0, 8, True)),
        ("IntDistribution", (0, 8, False, 0)),
    ],
)
def test_invalid_ranges_are_refused_as_optuna_refuses_them(
    kind: str, args: tuple
) -> None:
    with pytest.raises(ValueError):
        getattr(real.distributions, kind)(*args)
    with pytest.raises(ValueError):
        getattr(facade.distributions, kind)(*args)


@pytest.mark.parametrize(
    ("kind", "args"),
    [
        ("IntDistribution", (0, 10, False, 3)),
        ("FloatDistribution", (0.0, 1.0, False, 0.3)),
    ],
)
def test_a_trimmed_range_warns_at_the_caller(kind: str, args: tuple) -> None:
    with pytest.warns(UserWarning, match="not divisible") as warned:
        getattr(facade.distributions, kind)(*args)
    assert warned[0].filename == __file__


@pytest.mark.parametrize("kind", ["FloatDistribution", "IntDistribution"])
def test_unstepped_bounds_are_inclusive_as_in_optuna(kind: str) -> None:
    expected = getattr(real.distributions, kind)(2, 5)
    actual = getattr(facade.distributions, kind)(2, 5)
    for value in (1, 2, 3, 5, 6):
        assert actual._contains(value) == expected._contains(value), value


def test_a_native_bool_parameter_reads_back_as_optuna_categorical(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bools.db"
    native = atune.create_study(storage=str(path), seed=0)
    trial = native.ask()
    trial.suggest_bool("flag")
    native.tell(trial, 1.0)
    del trial, native
    study = facade.load_study(study_name=None, storage=f"sqlite:///{path}")
    (frozen,) = study.trials
    assert frozen.distributions["flag"] == real.distributions.CategoricalDistribution(
        (False, True)
    )


@pytest.mark.parametrize(
    ("kind", "args"),
    [
        ("FloatDistribution", (0.0, 1.0)),
        ("FloatDistribution", (1e-3, 1.0, True)),
        ("FloatDistribution", (0.0, 1.0, False, 0.25)),
        ("IntDistribution", (1, 9, False, 2)),
    ],
)
def test_numeric_distribution_repr_matches_optuna(kind: str, args: tuple) -> None:
    assert repr(getattr(facade.distributions, kind)(*args)) == repr(
        getattr(real.distributions, kind)(*args)
    )
