"""Regression tests for the release Python lock checker."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_CHECKER = Path(__file__).resolve().parents[2] / ".github/release/check_python_locks.py"
_SPEC = importlib.util.spec_from_file_location("atune_release_python_locks", _CHECKER)
assert _SPEC and _SPEC.loader
locks = importlib.util.module_from_spec(_SPEC)
sys.modules["atune_release_python_locks"] = locks
_SPEC.loader.exec_module(locks)


def test_freshness_uses_a_true_upgrade_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path, lock_path = locks.LOCK_SPECS[0]
    committed = lock_path.read_text(encoding="utf-8")
    captured: list[str] = []

    def fake_compile(command: list[str], **_: object) -> SimpleNamespace:
        captured.extend(command)
        Path(command[-1]).write_text(committed, encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(locks.subprocess, "run", fake_compile)
    assert locks.check_freshness(input_path, lock_path) == []
    assert "--upgrade" in captured
    custom = captured[captured.index("--custom-compile-command") + 1]
    assert "--upgrade" in custom
