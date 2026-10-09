"""Regression tests for the Rust action's bounded rustup PATH bootstrap."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = (
    ROOT / ".github/workflows/rust.yml",
    ROOT / ".github/workflows/docs.yml",
)
HELPER = ROOT / ".github/release/bootstrap_rustup_path.sh"


def workflow(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_executable(path: Path, body: str = "#!/usr/bin/env bash\nexit 0\n") -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _run_helper(
    *,
    path_entries: tuple[Path, ...],
    cargo_home: Path | str | None,
    github_path: Path,
    home: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GITHUB_PATH": str(github_path),
        "PATH": os.pathsep.join((str(entry) for entry in path_entries)),
    }
    if home is not None:
        env["HOME"] = str(home)
    if cargo_home is None:
        env.pop("CARGO_HOME", None)
    else:
        env["CARGO_HOME"] = str(cargo_home)
    return subprocess.run(
        ["/bin/bash", str(HELPER)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


@pytest.mark.parametrize("workflow_path", WORKFLOWS, ids=lambda path: path.name)
def test_every_rustup_action_has_the_bootstrap_immediately_before_it(
    workflow_path: Path,
) -> None:
    for job_name, job in workflow(workflow_path)["jobs"].items():
        steps = job.get("steps", [])
        for index, step in enumerate(steps):
            if step.get("uses", "").startswith("dtolnay/rust-toolchain@"):
                assert index > 0, job_name
                previous = steps[index - 1]
                assert previous.get("name") == "bootstrap rustup PATH"
                assert previous.get("shell") == "bash"
                assert (
                    previous.get("run")
                    == "bash .github/release/bootstrap_rustup_path.sh"
                )


def test_existing_path_rustup_wins_over_a_candidate_with_spaces(tmp_path: Path) -> None:
    existing_bin = tmp_path / "existing rustup/bin"
    existing_bin.mkdir(parents=True)
    existing_rustup = existing_bin / "rustup"
    _write_executable(existing_rustup)

    cargo_home = tmp_path / "cargo home"
    candidate_bin = cargo_home / "bin"
    candidate_bin.mkdir(parents=True)
    candidate = candidate_bin / "rustup"
    _write_executable(candidate, "#!/usr/bin/env bash\nprintf candidate\n")
    before = candidate.read_bytes()
    github_path = tmp_path / "github path"

    result = _run_helper(
        path_entries=(existing_bin, Path(os.defpath)),
        cargo_home=cargo_home,
        github_path=github_path,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert not github_path.exists()
    assert candidate.read_bytes() == before


def test_valid_cargo_proxy_is_published_without_replacement(tmp_path: Path) -> None:
    cargo_home = tmp_path / "cargo home with spaces"
    candidate_bin = cargo_home / "bin"
    candidate_bin.mkdir(parents=True)
    candidate = candidate_bin / "rustup"
    _write_executable(candidate)
    before = candidate.read_bytes()
    github_path = tmp_path / "github path"

    result = _run_helper(
        path_entries=(tmp_path / "empty PATH entry",),
        cargo_home=cargo_home,
        github_path=github_path,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert github_path.read_text(encoding="utf-8") == f"{candidate_bin}\n"
    assert candidate.read_bytes() == before


def test_present_unusable_cargo_proxy_fails_clearly_and_is_untouched(
    tmp_path: Path,
) -> None:
    cargo_home = tmp_path / "cargo home"
    candidate_bin = cargo_home / "bin"
    candidate_bin.mkdir(parents=True)
    candidate = candidate_bin / "rustup"
    candidate.write_text("not executable", encoding="utf-8")
    before = candidate.read_bytes()
    github_path = tmp_path / "github path"

    result = _run_helper(
        path_entries=(tmp_path / "empty PATH entry",),
        cargo_home=cargo_home,
        github_path=github_path,
    )

    assert result.returncode != 0
    assert "rustup proxy exists but is not executable" in result.stderr
    assert candidate.read_bytes() == before
    assert not github_path.exists()


def test_absent_cargo_proxy_leaves_pinned_action_installation_unchanged(
    tmp_path: Path,
) -> None:
    cargo_home = tmp_path / "missing cargo home"
    github_path = tmp_path / "github path"

    result = _run_helper(
        path_entries=(tmp_path / "empty PATH entry",),
        cargo_home=cargo_home,
        github_path=github_path,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert not github_path.exists()


@pytest.mark.parametrize("unusable", ["directory", "dangling symlink"])
def test_non_file_cargo_proxy_is_not_treated_as_absent(
    tmp_path: Path, unusable: str
) -> None:
    cargo_home = tmp_path / "cargo home"
    candidate_bin = cargo_home / "bin"
    candidate_bin.mkdir(parents=True)
    candidate = candidate_bin / "rustup"
    if unusable == "directory":
        candidate.mkdir()
    else:
        candidate.symlink_to(tmp_path / "nowhere")
    github_path = tmp_path / "github path"

    result = _run_helper(
        path_entries=(tmp_path / "empty PATH entry",),
        cargo_home=cargo_home,
        github_path=github_path,
    )

    assert result.returncode != 0
    assert "rustup proxy exists but is not executable" in result.stderr
    assert not github_path.exists()


@pytest.mark.parametrize("cargo_home", [None, ""])
def test_home_fallback_handles_unset_or_empty_cargo_home_and_symlink_proxy(
    tmp_path: Path, cargo_home: Path | str | None
) -> None:
    home = tmp_path / "isolated home with spaces"
    candidate_bin = home / ".cargo" / "bin"
    candidate_bin.mkdir(parents=True)
    target = tmp_path / "rustup target"
    _write_executable(target)
    candidate = candidate_bin / "rustup"
    candidate.symlink_to(target)
    github_path = tmp_path / "github path"
    existing_entry = tmp_path / "existing path entry"
    github_path.write_text(f"{existing_entry}\n", encoding="utf-8")

    result = _run_helper(
        path_entries=(tmp_path / "empty PATH entry",),
        cargo_home=cargo_home,
        github_path=github_path,
        home=home,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert github_path.read_text(encoding="utf-8") == (
        f"{existing_entry}\n{candidate_bin}\n"
    )
    assert candidate.is_symlink()
    assert candidate.resolve() == target
