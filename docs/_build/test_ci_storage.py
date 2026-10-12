"""workflows write no GitHub Actions storage outside publication."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))
HELPER = ROOT / ".github/release/retain_outputs.sh"
UPLOAD = "actions/upload-artifact@"
# Release staging and publication are the transport leaves in place until
# release artifacts move off Actions storage or the owner re-authorizes them.
PUBLICATION = {
    "release-staging.yml": None,
    "docs.yml": "github.event_name == 'release'",
    "wheels.yml": "github.event_name == 'release'",
}


def steps(path: Path) -> list[dict[str, Any]]:
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [step for job in parsed["jobs"].values() for step in job.get("steps", [])]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_no_actions_cache(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "Swatinem/rust-cache" not in text
    assert "actions/cache@" not in text
    for step in steps(path):
        assert "sccache" not in step.get("with", {}), step.get("name")


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_artifacts_only_on_publication(path: Path) -> None:
    for step in steps(path):
        if not step.get("uses", "").startswith(UPLOAD):
            continue
        assert path.name in PUBLICATION, step.get("name")
        guard = PUBLICATION[path.name]
        if guard is not None:
            assert guard in step.get("if", ""), step.get("name")


def run_helper(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ["PATH"],
        "RUNNER_WORKSPACE": str(tmp_path / "workspace"),
        "GITHUB_RUN_ID": "7",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "RUNNER_NAME": "test-runner",
    }
    return subprocess.run(
        ["bash", str(HELPER), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_helper_copies_files_and_directories_and_logs_digests(tmp_path: Path) -> None:
    (tmp_path / "curves.txt").write_text("a\n", encoding="utf-8")
    (tmp_path / "spike-1").mkdir()
    (tmp_path / "spike-1/log.txt").write_text("b\n", encoding="utf-8")

    result = run_helper(tmp_path, "evidence", "curves.txt", "spike-1")

    assert result.returncode == 0, result.stderr
    out = tmp_path / "workspace/ci-outputs/7-2/evidence"
    assert (out / "curves.txt").read_text(encoding="utf-8") == "a\n"
    assert (out / "spike-1/log.txt").read_text(encoding="utf-8") == "b\n"
    # sha256("a\n") and sha256("b\n")
    assert (
        "87428fc522803d31065e7bce3cf03fe475096631e5e07bbd7a0fde60c4cf25c7  curves.txt"
        in result.stdout
    )
    assert (
        "0263829989b6fd954f72baaf2fc64bc2e2f01d692d4de72986ea808f6e99813f  spike-1/log.txt"
        in result.stdout
    )
    assert "curves.txt" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_helper_fails_on_a_missing_path_unless_allowed(tmp_path: Path) -> None:
    strict = run_helper(tmp_path, "evidence", "absent.txt")
    assert strict.returncode == 1
    assert "no output at absent.txt" in strict.stderr

    lenient = run_helper(tmp_path, "--allow-missing", "evidence", "absent.txt")
    assert lenient.returncode == 0, lenient.stderr
    assert "(missing)  absent.txt" in lenient.stdout


def test_helper_refuses_to_overwrite(tmp_path: Path) -> None:
    (tmp_path / "curves.txt").write_text("a\n", encoding="utf-8")
    assert run_helper(tmp_path, "evidence", "curves.txt").returncode == 0
    again = run_helper(tmp_path, "evidence", "curves.txt")
    assert again.returncode == 1
    assert "refusing to overwrite" in again.stderr
