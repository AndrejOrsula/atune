"""Unit tests for the documentation dependency lock checker."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "atune_requirements_lock", Path(__file__).with_name("check_requirements_lock.py")
)
assert _SPEC and _SPEC.loader
lock = importlib.util.module_from_spec(_SPEC)
sys.modules["atune_requirements_lock"] = lock
_SPEC.loader.exec_module(lock)


def test_direct_input_has_four_exact_pins() -> None:
    direct = lock.direct_requirements(lock.INPUT.read_text(encoding="utf-8"))
    assert direct == {
        "mike": "2.2.0",
        "mkdocs-macros-plugin": "1.5.0",
        "mkdocs-material": "9.7.7",
        "mkdocstrings": "1.0.6",
    }


def test_checked_in_lock_shape_is_hash_pinned() -> None:
    assert lock.check_shape() == []


def test_direct_parser_rejects_floating_or_options() -> None:
    with pytest.raises(ValueError, match="not an exact package pin"):
        lock.direct_requirements("mkdocs-material>=9\n")


def test_lock_parser_rejects_a_package_without_a_hash() -> None:
    with pytest.raises(ValueError, match="no sha256 distribution hash"):
        lock.lock_requirements("example==1.0\n")


def test_freshness_rejects_a_stale_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    committed = lock.LOCK.read_text(encoding="utf-8")
    stale = tmp_path / "requirements.txt"
    stale.write_text(committed + "# stale test\n", encoding="utf-8")
    monkeypatch.setattr(lock, "LOCK", stale)

    def fake_compile(command: list[str], **_: object) -> SimpleNamespace:
        assert "--upgrade" in command
        custom = command[command.index("--custom-compile-command") + 1]
        assert "--upgrade" in custom
        Path(command[-1]).write_text(committed, encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(lock.subprocess, "run", fake_compile)
    failures = lock.check_freshness()
    assert failures and "stale" in failures[0]
