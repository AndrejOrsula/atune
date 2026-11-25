"""Tiny native reference smoke tests; no network or large measurements."""

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import overhead
import pytest

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize("arm", ["optuna", "rustuna"])
def test_tiny_reference_reaches_storage_counts_and_cleans_up(arm, tmp_path):
    pytest.importorskip(
        arm, reason=f"{arm} not installed; pinned reference smoke unavailable"
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "out.json"
    result = subprocess.run(
        [
            sys.executable,
            str(HERE / "overhead.py"),
            "--arms",
            arm,
            "--trials",
            "20,60",
            "--backends",
            "mem,journal,sqlite",
            "--repeats",
            "2",
            "--seed",
            "7",
            "--out",
            str(out),
        ],
        env={
            **os.environ,
            "TMPDIR": str(scratch),
            "TEMP": str(scratch),
            "TMP": str(scratch),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(out.read_text())
    assert report["schema"] == "atune.overhead"
    assert report["version"] == 1
    assert report["protocol"] == "random-ask-suggest-tell-zero-v1"
    assert report["cleanup_completed"] is True
    assert report["identity"]["toolchain"].startswith("Python ")
    assert len(report["rows"]) == 12
    combinations = set()
    for row in report["rows"]:
        assert row["arm"] == arm
        assert row["tool_version"] == overhead.PINS[arm]
        assert row["trials"] in (20, 60)
        assert (
            row["stored_trials"]
            == row["completed_trials"]
            == row["window"]
            == row["trials"]
        )
        assert row["repeat"] in (0, 1)
        assert row["seed"] == 7 + row["repeat"]
        assert row["backend"] in overhead.BACKENDS
        combinations.add((row["backend"], row["trials"], row["repeat"]))
        assert (
            0 < row["q1_ns"] <= row["median_ns"] <= row["q3_ns"] <= row["total_wall_ns"]
        )
        assert row["iqr_ns"] == row["q3_ns"] - row["q1_ns"]
    assert len(combinations) == 12
    assert len(result.stdout.splitlines()) == 13
    assert list(scratch.iterdir()) == []
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_pins_fail_clearly_before_running():
    with patch.object(importlib.metadata, "version", return_value="0.0.0"):
        with pytest.raises(
            RuntimeError, match="optuna==5.1.0 required; installed 0.0.0"
        ):
            overhead.pinned_module("optuna")
    with patch.object(
        importlib.metadata,
        "version",
        side_effect=importlib.metadata.PackageNotFoundError,
    ):
        with pytest.raises(
            RuntimeError, match="rustuna==0.3.1 required; package is not installed"
        ):
            overhead.pinned_module("rustuna")


def test_protocol_quartiles():
    assert overhead.quartile([7], 2) == 7
    assert [overhead.quartile([0, 10, 20, 30], i) for i in (1, 2, 3)] == [7.5, 15, 22.5]


@pytest.mark.parametrize(
    "args",
    [
        ["--trials", "0"],
        ["--trials", "20,20"],
        ["--trials", "20", "--backends", "missing"],
        ["--trials", "20", "--backends", "mem,mem"],
        ["--trials", "20", "--repeats", "0"],
        ["--trials", "20", "--seed", "4294967295", "--repeats", "2"],
    ],
)
def test_invalid_cli_does_not_write(args, tmp_path):
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit) as error:
        overhead.main([*args, "--out", str(out)])
    assert error.value.code == 2
    assert not out.exists()
