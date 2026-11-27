"""Required installed-wheel tests against Optuna 5.1.0; no dependency skips."""

from __future__ import annotations

import copy
import importlib.metadata
import json
import math
import shutil
import subprocess
import sys
import time
import venv
from pathlib import Path
from types import SimpleNamespace

import atune
import optuna
import pytest
from atune.optuna import to_optuna_study


@pytest.fixture(autouse=True)
def pinned_wheel() -> None:
    assert optuna.__version__ == "5.1.0", "the adapter tests require Optuna 5.1.0"
    assert "site-packages" in str(Path(atune.__file__).resolve())
    assert importlib.metadata.version("atune") == atune.__version__


_STABLE_TRIAL_FIELDS = (
    "number",
    "state",
    "value",
    "values",
    "constraints",
    "error",
    "user_attrs",
    "categorical_labels",
    "params",
    "intermediates",
    "intermediate_values",
    "last_step",
    "datetime_start",
    "datetime_complete",
    "duration",
    "distributions",
)


def _stable_trial_snapshot(trial: atune.FrozenTrial) -> dict[str, object]:
    """Copy every exposed trial field whose value can be read independently."""
    return {name: copy.deepcopy(getattr(trial, name)) for name in _STABLE_TRIAL_FIELDS}


def test_live_trial_record_equality_observes_lease_heartbeat() -> None:
    study = atune.create_study(seed=7)
    live = study.ask()
    live.suggest_float("x", 0.0, 1.0)
    before = study.trials[0]
    stable_before = _stable_trial_snapshot(before)

    deadline = time.monotonic() + 10.0
    after = before
    while time.monotonic() < deadline:
        after = study.trials[0]
        if after != before:
            break
        time.sleep(0.01)

    assert after != before, "the live lease must renew during the bounded wait"
    assert _stable_trial_snapshot(after) == stable_before
    assert after.state == "running"
    live.report(0.5, 1)
    mutated = study.trials[0]
    assert _stable_trial_snapshot(mutated) != stable_before
    study.tell(live, 0.5)


def test_distribution_states_attributes_and_isolation() -> None:
    study = atune.create_study(name="adapter", direction="maximize", seed=7)
    study.set_user_attr("nested", {"items": [1, True, None]})

    def suggestions(trial: atune.Trial) -> None:
        trial.suggest_float("float", -2.0, 2.0)
        trial.suggest_float("log_float", 0.001, 1.0, log=True)
        trial.suggest_float("step_float", 0.0, 1.0, step=0.25)
        trial.suggest_int("int", -3, 3)
        trial.suggest_int("log_int", 1, 32, log=True)
        trial.suggest_int("step_int", 0, 10, step=2)
        trial.suggest_categorical("cat", ["01", 2, False, 3.5])
        trial.suggest_bool("bool")
        trial.set_user_attr("payload", [None, {"x": 1}])
        trial.set_constraint("10", -1.0)
        trial.set_constraint("2", 2.0)

    for state in ("complete", "pruned", "failed"):
        live = study.ask()
        suggestions(live)
        live.report(0.5, 1)
        live.report(0.75, 2)
        if state == "complete":
            study.tell(live, 1.5)
        else:
            study.tell(live, state=state)
    running = study.ask()
    suggestions(running)
    running.report(0.25, 1)
    before = study.trials
    terminal_before = before[:3]
    running_before = _stable_trial_snapshot(before[3])
    copied = to_optuna_study(study)
    assert isinstance(copied._storage, optuna.storages.InMemoryStorage)
    assert copied.study_name == "adapter"
    assert copied.direction == optuna.study.StudyDirection.MAXIMIZE
    assert copied.user_attrs == study.user_attrs
    assert [trial.number for trial in copied.trials] == [0, 1, 2, 3]
    assert [trial.state.name for trial in copied.trials] == [
        "COMPLETE",
        "PRUNED",
        "FAIL",
        "RUNNING",
    ]
    for source, trial in zip(before, copied.trials, strict=True):
        assert trial.params == source.params
        assert trial.values == source.values
        assert trial.intermediate_values == source.intermediate_values
        expected_attrs = source.user_attrs
        if source.error is not None:
            expected_attrs["atune:error"] = source.error
        assert trial.user_attrs == expected_attrs
        if source.constraints is not None:
            assert trial.system_attrs["constraints"] == [2.0, -1.0]
        assert trial.distributions == {
            "float": optuna.distributions.FloatDistribution(-2.0, 2.0),
            "log_float": optuna.distributions.FloatDistribution(0.001, 1.0, log=True),
            "step_float": optuna.distributions.FloatDistribution(0.0, 1.0, step=0.25),
            "int": optuna.distributions.IntDistribution(-3, 3),
            "log_int": optuna.distributions.IntDistribution(1, 32, log=True),
            "step_int": optuna.distributions.IntDistribution(0, 10, step=2),
            "cat": optuna.distributions.CategoricalDistribution(["01", 2, False, 3.5]),
            "bool": optuna.distributions.CategoricalDistribution([False, True]),
        }
    copied.set_user_attr("nested", {"changed": True})
    copied.get_trials(deepcopy=False)[0].user_attrs["payload"].append("local")
    assert copied.trials[0].user_attrs["payload"][-1] == "local"
    copied.add_trial(optuna.trial.create_trial(value=0.0))
    source_after = study.trials
    assert source_after[:3] == terminal_before
    assert _stable_trial_snapshot(source_after[3]) == running_before
    assert study.user_attrs["nested"] == {"items": [1, True, None]}
    study.tell(running, 2.0)
    assert copied.trials[3].state == optuna.trial.TrialState.RUNNING
    assert len(copied.trials) == 5


def test_multi_objective_and_three_plots(tmp_path: Path) -> None:
    single = atune.create_study(seed=42)

    def objective(trial: atune.Trial) -> float:
        x = trial.suggest_float("x", -2.0, 2.0)
        return x * x

    single.optimize(objective, n_trials=20)
    copied = to_optuna_study(single)
    history = optuna.visualization.plot_optimization_history(copied)
    importance = optuna.visualization.plot_param_importances(
        copied, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42)
    )
    multi = atune.create_study(directions=["minimize", "maximize"], seed=42)
    multi.optimize(lambda trial: [trial.suggest_float("x", 0.0, 1.0), 1.0], n_trials=8)
    multi_copy = to_optuna_study(multi)
    assert [direction.name for direction in multi_copy.directions] == [
        "MINIMIZE",
        "MAXIMIZE",
    ]
    assert [trial.values for trial in multi_copy.trials] == [
        trial.values for trial in multi.trials
    ]
    pareto = optuna.visualization.plot_pareto_front(multi_copy)
    for name, figure in (
        ("history", history),
        ("importance", importance),
        ("pareto", pareto),
    ):
        assert figure.data, name
        path = tmp_path / f"{name}.html"
        figure.write_html(path, include_plotlyjs=True)
        assert path.stat().st_size > 1000
        assert "Plotly.newPlot" in path.read_text()


def test_empty_study_and_per_trial_ranges() -> None:
    study = atune.create_study(name="empty")
    assert to_optuna_study(study).trials == []
    for high in (1.0, 2.0):
        study.add_trial(
            atune.create_trial(
                value=0.5,
                params={"x": 0.5},
                distributions={"x": {"kind": "float", "low": 0.0, "high": high}},
            )
        )
    assert [
        trial.distributions["x"].high for trial in to_optuna_study(study).trials
    ] == [1.0, 2.0]


def test_waiting_state() -> None:
    # enqueue buffers templates rather than exposing WAITING trials, and
    # create_trial accepts terminal states only. Exercise the public read shape.
    state = "waiting"
    trial = SimpleNamespace(
        number=0,
        state=state,
        values=None,
        params={},
        distributions={},
        constraints=None,
        user_attrs={},
        error=None,
        intermediates=[(1, 0.5)],
        categorical_labels={},
    )
    study = SimpleNamespace(
        trials=[trial], directions=["minimize"], name=state, user_attrs={}
    )
    assert to_optuna_study(study).trials[0].state.name == "WAITING"


def test_real_paused_trial() -> None:
    study = atune.create_study()

    def pause(trial: atune.Trial) -> float:
        trial.report(0.5, 1)
        raise atune.Paused()

    study.optimize(pause, n_trials=1)
    before = study.trials
    assert before[0].state == "paused"
    copied = to_optuna_study(study)
    assert copied.trials[0].state.name == "RUNNING"
    assert copied.trials[0].intermediate_values == {1: 0.5}
    assert study.trials == before


def test_python_equal_payloads_keep_their_labels() -> None:
    # `1 == True` in Python, so Optuna's `choices.index` could not tell these
    # apart; the adapter keeps the labels, as the file converters do.
    study = atune.create_study(direction="minimize", seed=7)

    def objective(trial: atune.Trial) -> float:
        trial.suggest_categorical("x", [1, True])
        return 0.0

    study.optimize(objective, n_trials=1)
    copied = to_optuna_study(study).trials[0]
    assert copied.distributions["x"].choices == ("1", "True")
    assert copied.params["x"] in ("1", "True")


def test_rust_custom_labels_override_typed_payloads() -> None:
    # Rust may assign distinct labels to identical scalar payloads. Native
    # tests pin the accessor; this asserts the adapter consumes those labels.
    trial = SimpleNamespace(
        number=0,
        state="complete",
        values=[1.0],
        params={"cat": False},
        distributions={"cat": {"kind": "categorical", "choices": [False, False]}},
        categorical_labels={"cat": (["disabled", "off"], "off")},
        constraints=None,
        user_attrs={},
        error=None,
        intermediates=[],
    )
    study = SimpleNamespace(
        trials=[trial], directions=["minimize"], name="labels", user_attrs={}
    )
    copied = to_optuna_study(study).trials[0]
    assert copied.params == {"cat": "off"}
    assert copied.distributions["cat"].choices == ("disabled", "off")


def test_vector_intermediates_and_nan_mapping() -> None:
    trial = SimpleNamespace(
        number=0,
        state=atune.TrialState.PRUNED,
        values=[float("nan"), 2.0],
        params={},
        distributions={},
        constraints=[-1.0],
        user_attrs={},
        error=None,
        intermediates=[(1, [0.5, 9.0]), (2, [float("nan"), 8.0]), (3, [])],
        categorical_labels={},
    )
    study = SimpleNamespace(
        trials=[trial],
        directions=["minimize", "maximize"],
        name="nan",
        user_attrs={},
    )
    copied = to_optuna_study(study).trials[0]
    assert copied.state == optuna.trial.TrialState.FAIL
    assert copied.values is None
    assert copied.user_attrs == {
        "atune:original_state": "pruned",
        "atune:objective_not_finite": True,
    }
    assert copied.intermediate_values[1] == 0.5
    assert math.isnan(copied.intermediate_values[2])
    assert 3 not in copied.intermediate_values
    assert copied.system_attrs == {"constraints": [-1.0]}


def test_clean_import_and_missing_optional_dependency(tmp_path: Path) -> None:
    # An actual environment containing just the installed package; no Optuna,
    # NumPy, pytest or source checkout. No import mocking or probe-and-skip.
    clean = tmp_path / "clean"
    # Symlinked, as `python -m venv` does on POSIX: a copied interpreter from a
    # relocated build (the self-hosted runner's tool cache) cannot find its
    # standard library and dies on `import encodings`.
    venv.EnvBuilder(with_pip=False, symlinks=True).create(clean)
    python = clean / "bin" / "python"
    package_dir = Path(atune.__file__).resolve().parent
    site = (
        clean
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    shutil.copytree(package_dir, site / "atune")
    program = """
import importlib.util, json, sys
assert importlib.util.find_spec('optuna') is None
import atune
assert 'optuna' not in sys.modules
from atune.optuna import to_optuna_study
assert 'optuna' not in sys.modules
try:
    to_optuna_study(atune.create_study())
except ImportError as error:
    assert 'atune[optuna]' in str(error), str(error)
    print(json.dumps({'missing_optional': str(error)}))
else:
    raise AssertionError('missing Optuna must raise')
"""
    result = subprocess.run(
        [str(python), "-I", "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "atune[optuna]" in json.loads(result.stdout)["missing_optional"]


def test_bad_numbering_fails_instead_of_renumbering() -> None:
    study = SimpleNamespace(trials=[SimpleNamespace(number=7)])
    with pytest.raises(ValueError, match="zero-based"):
        to_optuna_study(study)


# --- Optuna journal/RDB file interop -----------------------------------------


def _typed(params: dict[str, object]) -> dict[str, tuple[str, object]]:
    """Pair each parameter value with its Python type name."""
    return {name: (type(value).__name__, value) for name, value in params.items()}


def _exported_source(tmp_path: Path) -> atune.Study:
    study = atune.create_study(
        name="interop",
        direction="maximize",
        storage=str(tmp_path / "source.atj"),
        seed=7,
    )
    study.set_user_attr("owner", {"team": "rl"})

    def objective(trial: atune.Trial) -> float:
        x = trial.suggest_float("x", -2.0, 2.0)
        layers = trial.suggest_int("layers", 1, 32, log=True)
        width = trial.suggest_categorical("width", [32, 64])
        mode = trial.suggest_categorical("mode", [True, "auto", 0.5])
        trial.suggest_bool("bias")
        trial.report(x, 1)
        if trial.number == 3:
            raise atune.Pruned()
        return -(x * x) + layers / 32 + width / 64 + (1.0 if mode == "auto" else 0.0)

    study.optimize(objective, n_trials=6)
    return study


def _assert_same_study(study: atune.Study, loaded: optuna.Study) -> None:
    assert loaded.study_name == study.name
    assert loaded.direction == optuna.study.StudyDirection.MAXIMIZE
    assert loaded.user_attrs["owner"] == {"team": "rl"}
    states = {"complete": "COMPLETE", "pruned": "PRUNED"}
    source = study.trials
    assert [trial.number for trial in loaded.trials] == [t.number for t in source]
    for expected, trial in zip(source, loaded.trials, strict=True):
        assert trial.state.name == states[expected.state]
        assert trial.values == expected.values
        assert _typed(trial.params) == _typed(expected.params)
        assert trial.intermediate_values == expected.intermediate_values
        assert trial.distributions["width"].choices == (32, 64)
        assert trial.distributions["mode"].choices == (True, "auto", 0.5)
        assert trial.distributions["bias"].choices == (False, True)
        assert trial.distributions["layers"] == optuna.distributions.IntDistribution(
            1, 32, log=True
        )


def test_export_optuna_journal_reads_back_in_optuna(tmp_path: Path) -> None:
    study = _exported_source(tmp_path)
    journal = tmp_path / "export.optuna.log"
    assert study.export_optuna_journal(journal) is None
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(journal))
    )
    _assert_same_study(study, optuna.load_study(study_name="interop", storage=storage))


def test_export_optuna_rdb_reads_back_in_optuna(tmp_path: Path) -> None:
    study = _exported_source(tmp_path)
    database = tmp_path / "export.db"
    assert study.export_optuna_rdb(str(database)) is None
    loaded = optuna.load_study(study_name="interop", storage=f"sqlite:///{database}")
    _assert_same_study(study, loaded)


def test_export_refuses_to_replace_the_study_file(tmp_path: Path) -> None:
    study = _exported_source(tmp_path)
    source = tmp_path / "source.atj"
    before = source.read_bytes()
    for export in (study.export_optuna_journal, study.export_optuna_rdb):
        with pytest.raises(atune.AtuneError):
            export(source)
    assert source.read_bytes() == before


def _optuna_journal(path: Path) -> optuna.Study:
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(path))
    )
    source = optuna.create_study(
        study_name="from-optuna",
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.RandomSampler(seed=3),
    )
    source.set_user_attr("origin", "optuna")

    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -1.0, 1.0)
        k = trial.suggest_int("k", 0, 8, step=2)
        width = trial.suggest_categorical("width", [32, 64, "auto"])
        flag = trial.suggest_categorical("flag", [False, True])
        trial.report(x * x, 1)
        if trial.number == 2:
            raise optuna.TrialPruned()
        return x * x + k + (0.5 if width == "auto" else 0.0) + float(flag)

    source.optimize(objective, n_trials=5)
    return source


def test_import_optuna_journal_matches_optuna(tmp_path: Path) -> None:
    path = tmp_path / "optuna.log"
    source = _optuna_journal(path)
    destination = str(tmp_path / "imported.atj")
    report = atune.import_optuna_journal(path, destination)
    assert isinstance(report, atune.OptunaImportReport)
    assert (report.studies, report.trials) == (1, 5)
    assert (report.parsed, report.attempted, report.committed) == (5, 5, 5)
    assert (report.incompatible, report.skipped_total) == (0, 0)
    assert report.skipped == []

    imported = atune.load_study(destination)
    assert imported.name == "from-optuna"
    assert imported.directions == ["minimize"]
    assert imported.user_attrs["origin"] == "optuna"
    states = {"COMPLETE": "complete", "PRUNED": "pruned"}
    trials = imported.trials
    assert [trial.number for trial in trials] == [t.number for t in source.trials]
    for expected, trial in zip(source.trials, trials, strict=True):
        assert trial.state == states[expected.state.name]
        assert _typed(trial.params) == _typed(expected.params)
        assert trial.intermediate_values == expected.intermediate_values
        if expected.state == optuna.trial.TrialState.COMPLETE:
            assert trial.values == expected.values
        assert trial.distributions["flag"] == {"kind": "bool"}
        assert trial.distributions["width"]["choices"] == [32, 64, "auto"]


def test_import_optuna_journal_limits_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "optuna.log"
    _optuna_journal(path)
    with pytest.raises(atune.AtuneError, match="Optuna import operations"):
        atune.import_optuna_journal(path, ":memory:", max_operations=1)
    with pytest.raises(atune.AtuneError, match="Optuna import source bytes"):
        atune.import_optuna_journal(path, ":memory:", max_source_bytes=0)
    report = atune.import_optuna_journal(
        str(path),
        ":memory:",
        max_source_bytes=1 << 20,
        max_line_bytes=1 << 16,
        max_operations=1 << 10,
        max_model_entries=1 << 10,
    )
    assert report.committed == 5
    assert "committed=5" in repr(report)
    garbage = tmp_path / "garbage.log"
    garbage.write_text("not json\n")
    with pytest.raises(atune.AtuneError):
        atune.import_optuna_journal(garbage, str(tmp_path / "unused.atj"))
