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
    cutoff = locks.exclude_newer()
    assert captured[captured.index("--exclude-newer") + 1] == cutoff
    custom = captured[captured.index("--custom-compile-command") + 1]
    assert "--upgrade" in custom
    assert f" --exclude-newer {cutoff} " in custom


def test_every_lock_header_records_the_one_resolution_instant() -> None:
    # the release locks and the documentation lock resolve at the same
    # recorded instant, so moving it is one edit plus a regeneration.
    cutoff = locks.exclude_newer()
    headers = {
        lock_path: (locks.ROOT / lock_path).read_text(encoding="utf-8").splitlines()[1]
        for lock_path in [
            *(lock_path for _, lock_path in locks.LOCK_SPECS),
            Path("docs/requirements.txt"),
        ]
    }
    assert len(headers) == 15
    for lock_path, header in headers.items():
        assert header.startswith(
            f"#    uv pip compile --upgrade --exclude-newer {cutoff} "
        ), lock_path


@pytest.mark.parametrize(
    "text",
    [
        "2026-10-29\n",
        "2026-10-29T00:00:00+01:00\n",
        "2026-13-01T00:00:00Z\n",
        "2026-10-29T00:00:00Z\n2026-10-30T00:00:00Z\n",
        "# only a comment\n",
    ],
    ids=["local-date", "offset", "month-13", "two-instants", "empty"],
)
def test_an_unusable_resolution_instant_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    instant = tmp_path / "python-lock-exclude-newer"
    instant.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        locks.exclude_newer(instant)

    def no_compile(command: list[str], **_: object) -> SimpleNamespace:
        raise AssertionError(f"uv ran without a resolution instant: {command}")

    monkeypatch.setattr(locks, "EXCLUDE_NEWER", instant)
    monkeypatch.setattr(locks.subprocess, "run", no_compile)
    input_path, lock_path = locks.LOCK_SPECS[0]
    [failure] = locks.check_freshness(input_path, lock_path)
    assert failure.startswith("no lock resolution instant:")


def test_a_python_floor_reaches_the_command_and_its_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = Path(".github/release/python-overhead-requirements.in")
    lock_path = Path(".github/release/python-overhead-requirements.txt")
    assert (input_path, lock_path) in locks.LOCK_SPECS
    committed = (locks.ROOT / lock_path).read_text(encoding="utf-8")
    captured: list[str] = []

    def fake_compile(command: list[str], **_: object) -> SimpleNamespace:
        captured.extend(command)
        Path(command[-1]).write_text(committed, encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(locks.subprocess, "run", fake_compile)
    monkeypatch.chdir(locks.ROOT)
    assert locks.check_freshness(input_path, lock_path) == []
    floor = captured.index("--python-version")
    assert captured[floor + 1] == "3.11"
    assert floor < captured.index(input_path.as_posix())
    custom = captured[captured.index("--custom-compile-command") + 1]
    assert "--python-version 3.11 " in custom
    assert custom in committed


def test_inputs_without_a_listed_floor_resolve_from_ci_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # without an explicit floor, uv takes it from the interpreter it
    # discovers, which on a host with uv-managed Pythons is the newest of them
    # rather than the CPython 3.10 on PATH, so every universal lock names CI's
    # floor itself.
    input_path, lock_path = locks.LOCK_SPECS[0]
    assert input_path not in locks.PYTHON_FLOORS
    committed = (locks.ROOT / lock_path).read_text(encoding="utf-8")
    captured: list[str] = []

    def fake_compile(command: list[str], **_: object) -> SimpleNamespace:
        captured.extend(command)
        Path(command[-1]).write_text(committed, encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(locks.subprocess, "run", fake_compile)
    monkeypatch.chdir(locks.ROOT)
    assert locks.check_freshness(input_path, lock_path) == []
    floor = captured.index("--python-version")
    assert captured[floor + 1] == "3.10"
    assert floor < captured.index(input_path.as_posix())
    custom = captured[captured.index("--custom-compile-command") + 1]
    assert "--python-version 3.10 " in custom
    assert custom in committed


def test_every_universal_lock_header_names_its_floor() -> None:
    for input_path, lock_path in locks.LOCK_SPECS:
        header = (locks.ROOT / lock_path).read_text(encoding="utf-8").splitlines()[1]
        floor = locks.PYTHON_FLOORS.get(input_path, locks.DEFAULT_PYTHON_FLOOR)
        assert f" --python-version {floor} " in header, lock_path


def test_cpu_callback_lock_keeps_platform_interpreter_and_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = locks.CALLBACK_INPUT
    lock_path = input_path.with_suffix(".txt")
    committed = (locks.ROOT / lock_path).read_text(encoding="utf-8")
    captured: list[str] = []

    def fake_compile(command: list[str], **_: object) -> SimpleNamespace:
        captured.extend(command)
        Path(command[-1]).write_text(committed, encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(locks.subprocess, "run", fake_compile)
    assert locks.check_freshness(input_path, lock_path) == []
    assert "--universal" not in captured
    for option, value in zip(
        locks.CALLBACK_ARGS[::2], locks.CALLBACK_ARGS[1::2], strict=True
    ):
        assert captured[captured.index(option) + 1] == value
    custom = captured[captured.index("--custom-compile-command") + 1]
    assert custom in committed
