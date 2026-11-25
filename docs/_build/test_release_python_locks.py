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
        # the CPU callback lock models the CPython 3.12 example gate.
        floor = (
            "3.12"
            if input_path == locks.CALLBACK_INPUT
            else locks.PYTHON_FLOORS.get(input_path, locks.DEFAULT_PYTHON_FLOOR)
        )
        assert f" --python-version {floor} " in header, lock_path


def test_direct_inputs_accept_exact_interpreter_marked_pins(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.in"
    requirements.write_text(
        "numpy==2.2.6 ; python_version < '3.11'\n"
        "numpy==2.5.5 ; python_version >= '3.12'\n",
        encoding="utf-8",
    )
    assert locks.parse_direct(requirements) == {
        ("numpy", "python_version < '3.11'"): "2.2.6",
        ("numpy", "python_version >= '3.12'"): "2.5.5",
    }


def test_direct_inputs_reject_conflicting_unmarked_duplicate_names(
    tmp_path: Path,
) -> None:
    requirements = tmp_path / "requirements.in"
    requirements.write_text("numpy==2.2.6\nNumpy==2.5.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate package"):
        locks.parse_direct(requirements)


def test_compatibility_constraints_compare_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / ".github/release"
    source.mkdir(parents=True)
    (source / "python-build-constraints.in").write_text(
        "maturin==1.16.0 ; python_version < '3.12'\n", encoding="utf-8"
    )
    (source / "python-build-constraints-compat.txt").write_text(
        "maturin==1.16.0 ; python_version >= '3.12'\n", encoding="utf-8"
    )
    monkeypatch.setattr(locks, "ROOT", tmp_path)
    failures = locks.check_compatibility_constraints()
    assert failures and "exact pins differ" in failures[0]


def test_direct_parser_reports_the_original_line_of_a_malformed_pin(
    tmp_path: Path,
) -> None:
    requirements = tmp_path / "requirements.in"
    requirements.write_text("\n# a comment\n\nnumpy>=2.2.6\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 4 is not an exact pin"):
        locks.parse_direct(requirements)


def test_direct_parser_ignores_comments_and_blank_lines(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.in"
    requirements.write_text("\n# comment\n\nnumpy==2.2.6\n", encoding="utf-8")
    assert locks.parse_direct(requirements) == {("numpy", None): "2.2.6"}


def test_check_shape_reports_a_missing_direct_input(tmp_path: Path) -> None:
    input_path = tmp_path / "missing.in"
    lock_path = tmp_path / "lock.txt"
    hash_value = "a" * 64
    lock_path.write_text(
        f"numpy==2.2.6 \\\n    --hash=sha256:{hash_value}\n", encoding="utf-8"
    )
    assert locks.check_shape(input_path, lock_path) == [
        f"missing direct input: {input_path}"
    ]


def test_check_shape_reports_a_missing_lock(tmp_path: Path) -> None:
    input_path = tmp_path / "requirements.in"
    lock_path = tmp_path / "missing.txt"
    input_path.write_text("numpy==2.2.6\n", encoding="utf-8")
    assert locks.check_shape(input_path, lock_path) == [f"missing lock: {lock_path}"]


def test_check_shape_reports_missing_pins_and_keeps_locked_packages(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "requirements.in"
    lock_path = tmp_path / "requirements.txt"
    input_path.write_text(
        "numpy==2.2.6\nscipy==1.15.3\nscikit-learn==1.7.2\n",
        encoding="utf-8",
    )
    lock_path.write_text(
        f"numpy==2.2.6 \\\n    --hash=sha256:{'a' * 64}\n", encoding="utf-8"
    )
    assert locks.check_shape(input_path, lock_path) == [
        f"{lock_path}: scipy direct pin '1.15.3' is not locked ([])",
        f"{lock_path}: scikit-learn direct pin '1.7.2' is not locked ([])",
    ]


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
    assert captured[captured.index("--python-version") + 1] == "3.12"
    for option, value in zip(
        locks.CALLBACK_ARGS[::2], locks.CALLBACK_ARGS[1::2], strict=True
    ):
        assert captured[captured.index(option) + 1] == value
    custom = captured[captured.index("--custom-compile-command") + 1]
    assert custom in committed


def test_main_default_reports_fresh_locks_with_uv_mocked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    committed_by_input = {
        input_path.as_posix(): (locks.ROOT / lock_path).read_text(encoding="utf-8")
        for input_path, lock_path in locks.LOCK_SPECS
    }

    def fake_compile(command: list[str], **_: object) -> SimpleNamespace:
        input_path = next(path for path in committed_by_input if path in command)
        Path(command[-1]).write_text(committed_by_input[input_path], encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(locks.subprocess, "run", fake_compile)
    assert locks.main([]) == 0
    captured = capsys.readouterr()
    assert captured.out == (
        f"fresh hash-locked release Python inputs: {len(locks.LOCK_SPECS)}\n"
    )
    assert captured.err == ""


def test_main_reports_real_shape_failure_without_running_uv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = Path("requirements.in")
    lock_path = Path("requirements.txt")
    monkeypatch.chdir(tmp_path)
    input_path.write_text("numpy==1.0\n", encoding="utf-8")
    lock_path.write_text(
        f"other==1.0 \\\n    --hash=sha256:{'a' * 64}\n", encoding="utf-8"
    )
    compatibility = tmp_path / ".github/release"
    compatibility.mkdir(parents=True)
    (compatibility / "python-build-constraints.in").write_text(
        "maturin==1.0\n", encoding="utf-8"
    )
    (compatibility / "python-build-constraints-compat.txt").write_text(
        "maturin==1.0\n", encoding="utf-8"
    )
    monkeypatch.setattr(locks, "ROOT", tmp_path)
    monkeypatch.setattr(locks, "LOCK_SPECS", ((input_path, lock_path),))

    def unexpected_uv(**_: object) -> SimpleNamespace:
        raise AssertionError("uv must not run after a shape failure")

    monkeypatch.setattr(locks.subprocess, "run", unexpected_uv)
    assert locks.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "error: requirements.txt: numpy direct pin '1.0' is not locked ([])\n"
    )


def test_main_rejects_unknown_arguments_with_argparse_usage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        locks.main(["--unknown"])
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert captured.out == ""
    assert captured.err.startswith("usage: check_python_locks.py")
    assert "unrecognized arguments: --unknown" in captured.err
