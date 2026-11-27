"""Canonical constrained-analysis checks against an installed atune wheel.

The journals are immutable checked-in evidence owned by ``atune_core``.  Each
test copies one journal before calling ``load_study`` because that Python entry
point opens a writable study.  Set ``ATUNE_CANONICAL_FIXTURE_DIR`` when this
file is copied outside the checkout.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import atune

# Immutable fixture manifest: these hashes pin the exact bytes shared with the
# core, facade, CLI, and GUI tests.
SHA256_MANIFEST = {
    "manifest.json": "e7a7c9ccb1502ed832d03032ade539a65a16988b8f56b733087e785f94fe2e80",
    "single.atj": "afe371d5099e723ba2563bd0b2115af64dfcf9af247d02966edc391f3fcbc76e",
    "multi.atj": "93439b7d9f8cf078066cd41d2396cce6ea65546b6a65b6e580551b54de32dd45",
}


def _fixture_root() -> Path:
    configured = os.environ.get("ATUNE_CANONICAL_FIXTURE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()

    # ``tests/test_canonical_analysis.py`` -> repository root.
    checkout = Path(__file__).resolve().parents[3]
    return checkout / "crates" / "atune_core" / "tests" / "fixtures" / "canonical"


def _source(name: str) -> Path:
    path = _fixture_root() / name
    assert path.is_file(), f"canonical fixture is missing: {path}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == SHA256_MANIFEST[name], (
        f"canonical fixture {path} changed: expected SHA-256 "
        f"{SHA256_MANIFEST[name]}, got {digest}"
    )
    return path


def _manifest() -> dict[str, Any]:
    manifest = json.loads(_source("manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == 1
    assert manifest["single"]["file"] == "single.atj"
    assert manifest["multi"]["file"] == "multi.atj"
    return manifest


def _assert_installed_wheel() -> None:
    package = Path(atune.__file__).resolve()
    source_packages = [
        ancestor / "crates" / "atune_py" / "python" / "atune"
        for ancestor in package.parents
        if (ancestor / "crates" / "atune_py" / "Cargo.toml").is_file()
    ]
    assert not any(
        package == source_package or source_package in package.parents
        for source_package in source_packages
    ), (
        f"atune resolved from the source tree ({package}); run with PYTHONPATH= "
        "and install the wheel in the test interpreter"
    )


def _copy_fixture(name: str, tmp_path: Path) -> tuple[Path, Path]:
    _assert_installed_wheel()
    source = _source(name)
    copied = tmp_path / name
    shutil.copyfile(source, copied)
    assert copied.read_bytes() == source.read_bytes()
    return source, copied


def _numbers(trials: list[atune.FrozenTrial]) -> list[int]:
    return [trial.number for trial in trials]


def test_canonical_fixture_manifest_and_hashes_are_pinned() -> None:
    manifest = _manifest()
    assert manifest["single"]["trial_count"] == 45
    assert manifest["multi"]["trial_count"] == 8
    # Force the journal entries through the same hash check as the manifest.
    _source(manifest["single"]["file"])
    _source(manifest["multi"]["file"])


def test_single_fixture_python_analysis_is_constraint_aware(tmp_path: Path) -> None:
    manifest = _manifest()["single"]
    assert manifest["explicit_empty"] == [42]
    assert manifest["undeclared"] == [43]
    source, copied = _copy_fixture(manifest["file"], tmp_path)
    source_before = source.read_bytes()

    study = atune.load_study(str(copied))
    trials = study.trials
    assert len(trials) == manifest["trial_count"]
    assert _numbers(trials) == list(range(45))

    # Declared vectors survive the Python boundary.  Explicit empty state and
    # absent state are distinct in storage but both mean undeclared in Python.
    assert trials[0].constraints == [1.0]
    assert all(trials[number].constraints == [-1.0] for number in range(1, 42))
    assert trials[42].constraints is None
    assert trials[43].constraints is None
    assert trials[44].constraints is None

    # The attractive infeasible trial and the malformed objective are never a
    # single-objective winner or front member.
    assert study.best_trial is not None
    assert study.best_trial.number == 1
    assert _numbers(study.best_trials) == [1]
    assert _numbers(study.pareto_front()) == [1]
    assert trials[44].state == "pruned"
    assert trials[44].value is None

    # The canonical feasible population has deterministic constrained
    # importance; an objective-only population would produce a different
    # ranking and values.
    importance = study.param_importance()
    assert list(importance) == ["y", "x"]
    assert importance["y"] == pytest.approx(0.5870267960949143)
    assert importance["x"] == pytest.approx(0.4129732039050858)
    assert sum(importance.values()) == pytest.approx(1.0)

    # Keep the established dataframe schema: constraints are a FrozenTrial
    # property, not a new dataframe column, and malformed values fail closed.
    dataframe = study.trials_dataframe()
    assert list(dataframe) == ["number", "state", "value", "param_x", "param_y"]
    assert all(len(column) == 45 for column in dataframe.values())
    assert dataframe["number"].dtype == np.dtype("int64")
    assert isinstance(dataframe["state"], list)
    assert dataframe["state"][44] == "pruned"
    assert dataframe["value"].dtype == np.dtype("float64")
    assert np.isnan(dataframe["value"][44])
    assert "constraints" not in dataframe

    assert source.read_bytes() == source_before


def test_multi_fixture_python_analysis_exposes_the_feasible_front(
    tmp_path: Path,
) -> None:
    manifest = _manifest()["multi"]
    assert manifest["explicit_empty"] == [5]
    assert manifest["undeclared"] == [6]
    source, copied = _copy_fixture(manifest["file"], tmp_path)
    source_before = source.read_bytes()

    study = atune.load_study(str(copied))
    trials = study.trials
    assert len(trials) == manifest["trial_count"]
    assert _numbers(trials) == list(range(8))
    assert trials[0].constraints == [1.0]
    assert all(trials[number].constraints == [-1.0] for number in range(1, 5))
    assert trials[5].constraints is None
    assert trials[6].constraints is None
    assert trials[7].constraints is None

    assert study.best_trial is None
    assert _numbers(study.best_trials) == [1, 2]
    assert _numbers(study.pareto_front()) == [1, 2]
    assert trials[0].number not in _numbers(study.pareto_front())
    assert trials[7].state == "pruned"
    # A width-one malformed multi-objective row still exposes its scalar
    # value, but it is excluded from multi-objective ranking and dataframe
    # values because the expected objective width is two.
    assert trials[7].values == [52.0]

    importance = study.param_importance()
    assert set(importance) == {"x", "y"}
    assert all(np.isfinite(value) and value >= 0.0 for value in importance.values())
    assert sum(importance.values()) == pytest.approx(1.0)

    dataframe = study.trials_dataframe()
    assert list(dataframe) == [
        "number",
        "state",
        "values_0",
        "values_1",
        "param_x",
        "param_y",
    ]
    assert all(len(column) == 8 for column in dataframe.values())
    assert isinstance(dataframe["state"], list)
    assert dataframe["state"][7] == "pruned"
    assert dataframe["values_0"].dtype == np.dtype("float64")
    assert dataframe["values_1"].dtype == np.dtype("float64")
    assert np.isnan(dataframe["values_0"][7])
    assert np.isnan(dataframe["values_1"][7])
    assert "constraints" not in dataframe

    assert source.read_bytes() == source_before


def test_single_fixture_python_reevaluation_uses_the_feasible_tune_winner(
    tmp_path: Path,
) -> None:
    manifest = _manifest()["single"]
    source, copied = _copy_fixture(manifest["file"], tmp_path)
    source_before = source.read_bytes()

    study = atune.load_study(str(copied))
    seen: list[tuple[int, int | None]] = []

    def objective(trial: atune.Trial) -> float:
        seen.append((trial.number, trial.replicate_index))
        return 5.0 + float(trial.replicate_index or 0)

    report = study.reevaluate(objective, 1)
    assert report.direction == "minimize"
    assert report.best == 1
    assert len(report.entries) == 1
    entry = report.entries[0]
    assert entry.number == 1
    assert entry.tune_value == pytest.approx(0.5)
    assert entry.test_value == pytest.approx(5.5)
    assert entry.overfit_gap == pytest.approx(5.0)
    assert seen == [(1, 0), (1, 1)]
    assert source.read_bytes() == source_before
