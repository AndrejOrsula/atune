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


def test_lock_parser_keeps_marker_qualified_versions_for_one_package() -> None:
    lock_text = """\
markdown==3.10.3 ; python_full_version < '3.11' \\
    --hash=sha256:aaaaaaaa
markdown==3.11 ; python_full_version >= '3.11' \\
    --hash=sha256:bbbbbbbb
"""
    parsed = lock.lock_requirements(lock_text)

    assert parsed == {"markdown": {"3.10.3", "3.11"}}


def test_lock_parser_rejects_unqualified_duplicate_packages() -> None:
    lock_text = """\
example==1.0 \\
    --hash=sha256:aaaaaaaa
example==2.0 \\
    --hash=sha256:bbbbbbbb
"""

    with pytest.raises(ValueError, match="duplicate package 'example'"):
        lock.lock_requirements(lock_text)


def test_lock_parser_rejects_identical_marker_qualified_duplicates() -> None:
    lock_text = """\
example==1.0 ; python_version < '3.11' \\
    --hash=sha256:aaaaaaaa
example==2.0 ; python_version < '3.11' \\
    --hash=sha256:bbbbbbbb
"""

    with pytest.raises(ValueError, match="duplicate package 'example'"):
        lock.lock_requirements(lock_text)


def test_shape_rejects_extra_version_on_another_marker_for_direct_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    direct = lock.direct_requirements(lock.INPUT.read_text(encoding="utf-8"))
    lock_path = tmp_path / "requirements.txt"
    lock_lines = ["# Generated with --universal"]
    for name, version in direct.items():
        if name == "mkdocs-material":
            lock_lines.extend(
                [
                    f"{name}=={version} ; python_full_version < '3.11' \\",
                    "    --hash=sha256:aaaaaaaa",
                    f"{name}==0.0.0 ; python_full_version >= '3.11' \\",
                    "    --hash=sha256:bbbbbbbb",
                ]
            )
        else:
            lock_lines.extend([f"{name}=={version} \\", "    --hash=sha256:aaaaaaaa"])
    lock_path.write_text("\n".join(lock_lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(lock, "LOCK", lock_path)

    failures = lock.check_shape()

    assert any(
        "mkdocs-material direct pin '9.7.7' does not match locked versions" in failure
        for failure in failures
    )


def test_freshness_rejects_a_stale_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    committed = lock.LOCK.read_text(encoding="utf-8")
    stale = tmp_path / "requirements.txt"
    stale.write_text(committed + "# stale test\n", encoding="utf-8")
    monkeypatch.setattr(lock, "LOCK", stale)

    def fake_compile(command: list[str], **_: object) -> SimpleNamespace:
        assert "--upgrade" in command
        constraints = command[command.index("--constraint") + 1]
        assert constraints == "docs/requirements-constraints.txt"
        cutoff = command[command.index("--exclude-newer") + 1]
        assert cutoff == lock.exclude_newer()
        custom = command[command.index("--custom-compile-command") + 1]
        assert "--upgrade" in custom
        assert custom == lock.compile_command(cutoff)
        assert "--constraint docs/requirements-constraints.txt" in custom
        Path(command[-1]).write_text(committed, encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(lock.subprocess, "run", fake_compile)
    failures = lock.check_freshness()
    assert failures and "stale" in failures[0]


def test_the_docs_lock_shares_the_release_resolution_instant() -> None:
    # One recorded instant for every lock, read from the release tree.
    assert lock.EXCLUDE_NEWER == lock.ROOT / ".github/release/python-lock-exclude-newer"
    cutoff = lock.exclude_newer()
    assert lock.LOCK.read_text(encoding="utf-8").splitlines()[1] == (
        f"#    {lock.compile_command(cutoff)}"
    )
