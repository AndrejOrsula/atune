"""Workflow venvs start empty: `_temp` outlives jobs on the self-hosted runners."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENV = re.compile(r'python3? -m venv ((?:--[\w-]+ )*)"\$\{?(\w+)\}?')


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
