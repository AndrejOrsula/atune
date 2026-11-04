"""Executable tests for the installed-wheel lifecycle probe."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "crates/atune_py/tests/safety/lifecycle.py"
TIMEOUT_SECONDS = 90
CASE_NAMES = {
    "success",
    "objective_failure",
    "unhandled_objective_failure",
    "callback_failure",
    "stop",
    "abandoned_trial",
    "queue_ownership",
    "n_jobs_concurrency",
    "numpy_exports",
}


def _test_python() -> str:
    """Select the explicit installed-wheel interpreter, or this test runner."""

    return os.environ.get("ATUNE_TEST_PYTHON", sys.executable)


def _run_probe(
    tmp_path: Path,
    *extra: str,
    expected_returncode: int = 0,
    cycles: int = 2,
    warmup: int = 1,
    env_overrides: dict[str, str] | None = None,
    debug_saveall: bool = False,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    """Run the public probe CLI in a checkout-independent working directory."""

    evidence = tmp_path / "lifecycle.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    if env_overrides:
        env.update(env_overrides)
    probe_args = [
        "--cycles",
        str(cycles),
        "--warmup",
        str(warmup),
        "--output",
        str(evidence),
        *extra,
    ]
    if debug_saveall:
        command = [
            _test_python(),
            "-s",
            "-c",
            (
                "import gc, runpy, sys; "
                "gc.set_debug(gc.DEBUG_SAVEALL); "
                "node = {}; node['self'] = node; del node; "
                "sys.argv = [sys.argv[1], *sys.argv[2:]]; "
                "runpy.run_path(sys.argv[0], run_name='__main__')"
            ),
            str(PROBE),
            *probe_args,
        ]
    else:
        command = [_test_python(), "-s", str(PROBE), *probe_args]
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == expected_returncode, (
        f"probe returned {completed.returncode}, expected {expected_returncode}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert evidence.is_file(), completed.stderr
    result = json.loads(evidence.read_text(encoding="utf-8"))
    assert isinstance(result, dict)
    return completed, result


def test_lifecycle_probe_reports_installed_wheel_identity_and_metrics(
    tmp_path: Path,
) -> None:
    _, result = _run_probe(tmp_path)

    assert result["schema"] == 1
    assert result["probe"] == "atune.python.lifecycle"
    assert result["passed"] is True
    assert result["mode"] == "normal"
    assert result["package"]["name"] == "atune"
    assert result["package"]["installed"] is True
    assert result["package"]["distribution_version"] == result["package"]["version"]
    assert result["package"]["origin"].startswith(
        result["package"]["distribution_location"]
    )
    assert result["package"]["origin"]
    assert "crates/atune_py/python/atune" not in result["package"]["origin"]
    assert result["interpreter"]["executable"] == str(Path(_test_python()).resolve())
    assert result["numpy"]["installed"] is True
    assert result["numpy"]["distribution_version"] == result["numpy"]["version"]
    assert result["numpy"]["origin"].startswith(
        result["numpy"]["distribution_location"]
    )
    assert result["allocator"]["pymalloc"] is not None
    assert "malloc_library" not in result["allocator"]
    assert result["config"] == {
        "cycles": 2,
        "warmup": 1,
        "trials_per_case": result["config"]["trials_per_case"],
        "memory_observer": "tracemalloc",
    }

    assert set(result["cases"]) == CASE_NAMES
    assert len(result["cycle_metrics"]) == 2
    assert [metric["cycle"] for metric in result["cycle_metrics"]] == [0, 1]
    for metric in result["cycle_metrics"]:
        assert set(metric) >= {
            "cycle",
            "tracemalloc_current_bytes",
            "tracemalloc_peak_bytes",
            "allocated_blocks",
            "rss_bytes",
            "release",
            "cases",
        }
        assert set(metric["cases"]) == CASE_NAMES
        assert metric["release"]["weakrefs_collected"] is True
        assert metric["release"]["retained_objects"] == []
        numpy_release = metric["cases"]["numpy_exports"]["release"]
        assert "number_array" in numpy_release["weakref_supported"]
        assert "value_array" in numpy_release["weakref_supported"]
        assert "multi_values_0_array" in numpy_release["weakref_supported"]
        assert "multi_values_1_array" in numpy_release["weakref_supported"]
        assert numpy_release["retained_objects"] == []
        assert (
            metric["cases"]["unhandled_objective_failure"]["checks"]["failure_reraised"]
            is True
        )
        assert metric["measurement_phase"] == "postrelease_spooled"

    retention = result["retention"]
    assert retention["memory_metric"] == "tracemalloc_current_bytes"
    assert retention["growth_limit_bytes"] > 0
    assert retention["accepted"] is True
    assert retention["rss_is_supplemental"] is True
    assert retention["measurement_phase"] == "postrelease_spooled"
    assert retention["baseline_phase"] == "postrelease_spooled"
    assert result["native_handle_release"]["status"] == (
        "separate_sanitizer_gate_required"
    )
    assert "study" in result["native_handle_release"]["unsupported_watch_labels"]
    assert "multi_study" in result["native_handle_release"]["unsupported_watch_labels"]
    assert result["acceptance_scope"] == "ownership_and_traced_growth"
    assert result["required_separate_gates"] == ["native_sanitizer"]


def test_lifecycle_probe_uses_increasing_cycle_counts(tmp_path: Path) -> None:
    evidence = tmp_path / "lifecycle.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    completed = subprocess.run(
        [
            _test_python(),
            "-s",
            str(PROBE),
            "--cycles",
            "3",
            "--warmup",
            "2",
            "--output",
            str(evidence),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(evidence.read_text(encoding="utf-8"))
    assert result["config"]["cycles"] == 3
    assert result["config"]["warmup"] == 2
    assert [metric["cycle"] for metric in result["cycle_metrics"]] == [0, 1, 2]
    assert [metric["workload_cycle"] for metric in result["cycle_metrics"]] == [
        1,
        2,
        3,
    ]
    assert len(result["warmup_metrics"]) == 2


def test_lifecycle_negative_control_fails_retention_gate(tmp_path: Path) -> None:
    _, result = _run_probe(
        tmp_path,
        "--negative-control",
        expected_returncode=1,
    )

    assert result["schema"] == 1
    assert result["mode"] == "negative-control"
    assert result["passed"] is False
    assert result["retention"]["accepted"] is False
    assert any(
        reason["kind"] in {"retained_object", "memory_growth"}
        for reason in result["failures"]
    )


def test_lifecycle_rejects_new_gc_garbage(tmp_path: Path) -> None:
    _, result = _run_probe(
        tmp_path,
        expected_returncode=1,
        debug_saveall=True,
    )

    assert result["passed"] is False
    assert any(
        reason["kind"] == "gc_garbage" and reason["new_count"] > 0
        for reason in result["failures"]
    )


def test_lifecycle_requires_explicit_malloc_label_for_effective_malloc(
    tmp_path: Path,
) -> None:
    _, result = _run_probe(
        tmp_path,
        expected_returncode=1,
        env_overrides={"ATUNE_ALLOCATOR": "default", "PYTHONMALLOC": "malloc"},
    )

    assert result["passed"] is False
    assert result["allocator"]["pythonmalloc_environment"] == "malloc"
    assert any(reason["kind"] == "allocator_identity" for reason in result["failures"])


def test_lifecycle_accepts_explicit_malloc_label(tmp_path: Path) -> None:
    _, result = _run_probe(
        tmp_path,
        "--allocator",
        "malloc",
        expected_returncode=0,
        env_overrides={"PYTHONMALLOC": "malloc"},
    )

    assert result["passed"] is True
    assert result["allocator"]["requested"] == "malloc"
    assert result["allocator"]["pythonmalloc_environment"] == "malloc"
    assert result["allocator"]["runtime_pymalloc"] is False


def test_lifecycle_asan_map_parser_deduplicates_real_runtimes() -> None:
    namespace = runpy.run_path(str(PROBE), run_name="lifecycle_fixture")
    parse_maps = namespace["_asan_runtime_paths_from_maps"]
    runtime_loaded = namespace["_asan_runtime_loaded"]
    maps = "\n".join(
        (
            "7f00-7f01 r-xp 0000 00:00 1 " "/tmp/sample-wheel/libatune-asan.so",
            "7f02-7f03 r-xp 0000 00:00 2 "
            "/opt/llvm/lib/clang/22/lib/linux/libclang_rt.asan-x86_64.so",
            "7f03-7f04 r--p 0000 00:00 2 "
            "/opt/llvm/lib/clang/22/lib/linux/libclang_rt.asan-x86_64.so",
            "7f04-7f05 rw-p 0000 00:00 3 "
            "/opt/llvm/lib/clang/22/lib/linux/libclang_rt.asan-x86_64.so "
            "(deleted)",
        )
    )

    paths = parse_maps(maps)
    assert paths == ["/opt/llvm/lib/clang/22/lib/linux/libclang_rt.asan-x86_64.so"]
    assert runtime_loaded(paths) is True
    assert runtime_loaded([]) is False
    assert runtime_loaded([*paths, "/usr/lib/libasan.so.8"]) is False


def test_lifecycle_asan_map_parser_accepts_the_per_target_runtime_name() -> None:
    namespace = runpy.run_path(str(PROBE), run_name="lifecycle_fixture")
    parse_maps = namespace["_asan_runtime_paths_from_maps"]
    runtime = "/opt/llvm/lib/clang/22/lib/x86_64-unknown-linux-gnu/libclang_rt.asan.so"
    maps = "\n".join(
        (
            f"7f00-7f01 r-xp 0000 00:00 1 {runtime}",
            "7f02-7f03 r-xp 0000 00:00 2 "
            "/opt/llvm/lib/clang/22/lib/x86_64-unknown-linux-gnu/"
            "libclang_rt.asan_cxx.so",
        )
    )

    assert parse_maps(maps) == [runtime]


def test_lifecycle_rejects_unproven_none_observer(tmp_path: Path) -> None:
    _, result = _run_probe(
        tmp_path,
        "--allocator",
        "sanitizer",
        "--memory-observer",
        "none",
        expected_returncode=1,
    )

    assert result["passed"] is False
    assert result["config"]["memory_observer"] == "none"
    assert any(reason["kind"] == "memory_observer" for reason in result["failures"])


def test_lifecycle_rejects_growth_control_without_observer(tmp_path: Path) -> None:
    _, result = _run_probe(
        tmp_path,
        "--memory-observer",
        "none",
        "--negative-growth-control",
        expected_returncode=1,
    )

    assert result["passed"] is False
    assert any(
        reason["kind"] == "memory_observer"
        and "negative-growth-control" in reason["message"]
        for reason in result["failures"]
    )


# Runs on the installed-wheel interpreter, not the pytest one: `run` imports
# atune, and the runner may resolve it from the source checkout or not at all.
_NONE_OBSERVER_DRIVER = """
import json, runpy, sys

probe, output = sys.argv[1], sys.argv[2]
namespace = runpy.run_path(probe, run_name="lifecycle_fixture")


class TracemallocForbidden:
    def start(self, *args, **kwargs):
        raise AssertionError("none observer must not start tracemalloc")

    def stop(self):
        raise AssertionError("none observer must not stop tracemalloc")

    def get_traced_memory(self):
        raise AssertionError("none observer must not read tracemalloc")


fake_allocator = {
    "requested": "sanitizer",
    "pythonmalloc_environment": None,
    "pymalloc": False,
    "runtime_pymalloc": False,
    "with_pymalloc": 0,
    "asan_configured": True,
    "asan_runtime_loaded": True,
    "asan_runtime_paths": ["/fixture/libclang_rt.asan-x86_64.so"],
    "asan_runtime_count": 1,
    "without_pymalloc_configured": True,
    "config_args": "--without-pymalloc -fsanitize=address",
    "tracemalloc_frames": 25,
}
module_globals = namespace["run"].__globals__
module_globals["tracemalloc"] = TracemallocForbidden()
module_globals["_allocator_info"] = lambda _: fake_allocator
args = namespace["_parser"]().parse_args(
    [
        "--cycles", "2",
        "--warmup", "1",
        "--allocator", "sanitizer",
        "--memory-observer", "none",
        "--output", output,
    ]
)
report = namespace["run"](args)
with open(output + ".report", "w", encoding="utf-8") as handle:
    json.dump(report, handle)
"""


def test_lifecycle_none_observer_runs_all_cases_without_tracemalloc(
    tmp_path: Path,
) -> None:
    output = tmp_path / "none.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    completed = subprocess.run(
        [_test_python(), "-s", "-c", _NONE_OBSERVER_DRIVER, str(PROBE), str(output)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == 0, (
        f"driver returned {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    report = json.loads(Path(f"{output}.report").read_text(encoding="utf-8"))

    assert report["passed"] is True
    assert report["acceptance_scope"] == "ownership_only"
    assert report["required_separate_gates"] == [
        "native_sanitizer",
        "traced_growth_normal_and_malloc",
    ]
    assert report["retention"]["accepted"] is None
    assert report["retention"]["growth_status"] == "unavailable"
    assert report["retention"]["growth_gate"] == (
        "separate_traced_growth_gate_required"
    )
    assert all(set(metric["cases"]) == CASE_NAMES for metric in report["cycle_metrics"])
    assert all(
        metric["tracemalloc_current_bytes"] is None
        for metric in report["cycle_metrics"]
    )


def test_lifecycle_none_observer_check_ignores_the_runner_interpreters_atune(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """The none-observer check runs on ``ATUNE_TEST_PYTHON``, not this runner.

    The pytest interpreter may resolve ``atune`` from the source checkout (an
    editable install) or not at all; neither may decide this check.
    """

    class AtuneImportForbidden:
        def find_spec(self, name: str, *args: Any, **kwargs: Any) -> None:
            if name == "atune" or name.startswith("atune."):
                raise ModuleNotFoundError(f"runner atune import: {name}")
            return None

    for name in [n for n in sys.modules if n == "atune" or n.startswith("atune.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [AtuneImportForbidden(), *sys.meta_path])

    test_lifecycle_none_observer_runs_all_cases_without_tracemalloc(tmp_path)


def test_lifecycle_growth_control_fails_memory_bound_without_object_retention(
    tmp_path: Path,
) -> None:
    _, result = _run_probe(
        tmp_path,
        "--negative-growth-control",
        expected_returncode=1,
    )

    assert result["schema"] == 1
    assert result["mode"] == "negative-growth-control"
    assert result["passed"] is False
    assert result["retention"]["accepted"] is False
    failure_kinds = {reason["kind"] for reason in result["failures"]}
    assert "memory_growth" in failure_kinds
    assert "retained_object" not in failure_kinds
    for metric in [*result["warmup_metrics"], *result["cycle_metrics"]]:
        assert metric["release"]["weakrefs_collected"] is True
        assert metric["release"]["retained_objects"] == []


def test_lifecycle_cli_rejects_unknown_allocator_label(tmp_path: Path) -> None:
    evidence = tmp_path / "invalid-allocator.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    completed = subprocess.run(
        [
            _test_python(),
            "-s",
            str(PROBE),
            "--allocator",
            "unknown",
            "--cycles",
            "2",
            "--warmup",
            "1",
            "--output",
            str(evidence),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == 2
    assert not evidence.exists()
    assert "invalid choice" in completed.stderr


def test_lifecycle_cli_rejects_non_positive_work_counts(tmp_path: Path) -> None:
    evidence = tmp_path / "invalid.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    completed = subprocess.run(
        [
            _test_python(),
            "-s",
            str(PROBE),
            "--cycles",
            "0",
            "--warmup",
            "1",
            "--output",
            str(evidence),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode != 0
    assert not evidence.exists()
    assert "positive" in completed.stderr


def test_lifecycle_ci_bound_accepts_64_measured_cycles(tmp_path: Path) -> None:
    _, result = _run_probe(tmp_path, cycles=64, warmup=1)

    assert result["passed"] is True
    assert len(result["cycle_metrics"]) == 64


def test_lifecycle_atune_free_control_imports_numpy_without_atune(
    tmp_path: Path,
) -> None:
    completed, result = _run_probe(tmp_path, "--atune-free-control")

    assert result["mode"] == "atune-free-control"
    assert result["control"]["kind"] == "atune_free_numpy_import"
    assert result["passed"] is True
    assert result["failures"] == []
    assert result["atune_modules"] == []
    assert result["pinned_references"] == ["numpy._core.multiarray._ARRAY_API"]
    assert result["package"]["installed"] is False
    assert result["numpy"]["installed"] is True
    assert result["warmup_metrics"] == []
    assert result["cycle_metrics"] == []
    assert "atune-free control passed" in completed.stdout


def test_lifecycle_probe_accepts_an_explicit_no_atune_free_control(
    tmp_path: Path,
) -> None:
    completed, result = _run_probe(tmp_path, "--no-atune-free-control")

    assert result["mode"] == "normal"
    assert result["passed"] is True
    assert result["package"]["installed"] is True
    assert "pinned_references" not in result
    assert "lifecycle probe passed" in completed.stdout


def test_lifecycle_atune_free_control_excludes_negative_controls(
    tmp_path: Path,
) -> None:
    evidence = tmp_path / "invalid-control.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    completed = subprocess.run(
        [
            _test_python(),
            "-s",
            str(PROBE),
            "--atune-free-control",
            "--negative-control",
            "--cycles",
            "2",
            "--warmup",
            "1",
            "--output",
            str(evidence),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == 2
    assert not evidence.exists()
    assert "not allowed with argument" in completed.stderr
