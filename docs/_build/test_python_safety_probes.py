"""The deliberate native defects must be detected by the real sanitizer."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="native sanitizer controls are Linux-only"
)
SOURCE = Path(__file__).resolve().parents[2] / ".github/release/python_safety_probe.c"


def _native_env(*, compiler: bool = False) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"LD_PRELOAD", "LD_LIBRARY_PATH", "ASAN_OPTIONS", "LSAN_OPTIONS"}
    }
    if compiler and os.environ.get("ATUNE_SAFETY_COMPILER_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = os.environ["ATUNE_SAFETY_COMPILER_LIBRARY_PATH"]
    return env


def test_native_probe_refuses_an_uninstrumented_build(tmp_path: Path) -> None:
    compiler = shutil.which(os.environ.get("ATUNE_SAFETY_CC", "cc"))
    assert compiler, "a C compiler is required for the Python safety controls"
    result = subprocess.run(
        [
            compiler,
            "-DATUNE_SAFETY_STANDALONE",
            str(SOURCE),
            "-o",
            str(tmp_path / "probe"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env=_native_env(compiler=True),
    )
    assert result.returncode != 0
    assert (
        "this test fixture requires AddressSanitizer instrumentation" in result.stderr
    )


@pytest.fixture
def native_probe(tmp_path: Path) -> Path:
    compiler = shutil.which(os.environ.get("ATUNE_SAFETY_CC", "cc"))
    assert compiler, "a C compiler is required for the Python safety controls"
    output = tmp_path / "probe"
    subprocess.run(
        [
            compiler,
            "-O0",
            "-g",
            "-fno-omit-frame-pointer",
            "-fsanitize=address",
            "-pthread",
            "-no-pie",
            "-DATUNE_SAFETY_STANDALONE",
            str(SOURCE),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        env=_native_env(compiler=True),
    )
    return output


@pytest.mark.parametrize(
    ("mode", "diagnostic"),
    [
        ("clean", None),
        ("leak", "12345 byte(s) leaked in 1 allocation(s)"),
        ("invalid-access", "AddressSanitizer: heap-use-after-free"),
    ],
)
def test_real_sanitizer_detects_deliberate_defects(
    native_probe: Path, mode: str, diagnostic: str | None
) -> None:
    env = _native_env()
    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:abort_on_error=0"
    result = subprocess.run(
        [str(native_probe), mode],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    if diagnostic is None:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "clean control completed"
        assert "Sanitizer" not in result.stderr
    else:
        assert result.returncode != 0
        assert diagnostic in result.stderr
