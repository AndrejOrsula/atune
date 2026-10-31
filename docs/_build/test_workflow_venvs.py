"""Workflow venvs start empty, on the interpreter the job installed.

`_temp` outlives jobs on the self-hosted runners, and so does the account's uv
data, with the managed Pythons in it.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENV = re.compile(r'python3? -m venv ((?:--[\w-]+ )*)"\$\{?(\w+)\}?')
UV_VENV = re.compile(r"uv venv --python (\S+)")


def fresh(variable: str, text: str) -> bool:
    """Whether `variable` is a new `mktemp -d` directory or a path inside one."""
    for value in re.findall(rf'^\s*{variable}="([^"\n]*)', text, re.MULTILINE):
        if value.startswith("$(mktemp -d"):
            return True
        parent = re.match(r"\$\{?(\w+)\}?/", value)
        if parent and parent.group(1) != variable and fresh(parent.group(1), text):
            return True
    return False


def test_fixed_path_venvs_are_cleared() -> None:
    seen = 0
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        for options, variable in VENV.findall(text):
            seen += 1
            assert "--clear" in options or fresh(
                variable, text
            ), f"{path.name}: venv at ${variable}"
    assert seen >= 10


def test_uv_venvs_use_the_interpreter_setup_python_installed() -> None:
    """Given only a version, uv prefers a managed CPython of that version.

    On a self-hosted runner sharing an account's uv data that is another build:
    pyo3 then pairs setup-python's `libpython` with its standard library, and
    the embedded interpreter cannot import `math`.
    """
    seen = 0
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        for interpreter in UV_VENV.findall(path.read_text(encoding="utf-8")):
            seen += 1
            assert (
                interpreter == '"$pythonLocation/bin/python3"'
            ), f"{path.name}: uv venv --python {interpreter}"
    assert seen >= 7
