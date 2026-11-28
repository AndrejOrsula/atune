"""Keep hosted workflow artifacts bounded and useful."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))
UPLOAD = "actions/upload-artifact@"
ARTIFACT_NAMES = {
    "bench.yml": {
        f"{prefix}${{{{ github.run_id }}}}-${{{{ github.run_attempt }}}}"
        for prefix in (
            "sampler-curves-",
            "sampler-diagnostics-",
            "kurobako-results-",
            "kurobako-diagnostics-",
            "benchmark-page-",
            "benchmark-page-diagnostics-",
        )
    },
    "cli.yml": {"cli-${{ matrix.platform.target }}"},
    "docs.yml": {"docs-wheel", "docs-deploy-inputs"},
    "release-staging.yml": {
        "release-wheel-${{ matrix.platform.os }}-${{ matrix.platform.arch }}",
        "release-staging-cargo-deny-${{ github.run_id }}",
        "release-staging-evidence-${{ github.run_id }}-${{ github.run_attempt }}",
    },
    "rust.yml": {
        "live-nfs-${{ github.run_id }}-${{ github.run_attempt }}",
        "live-nfs-diagnostics-${{ github.run_id }}-${{ github.run_attempt }}",
        "gitleaks-evidence-${{ github.run_attempt }}",
    },
    "sanitizer.yml": {"python-safety-${{ github.run_id }}-${{ github.run_attempt }}"},
    "wheels.yml": {
        "wheel-abi3-${{ matrix.platform.os }}-${{ matrix.platform.arch }}",
        "sdist",
    },
}
ARTIFACT_PATHS = {
    "bench.yml": {
        "sampler-curves-${{ github.run_id }}-${{ github.run_attempt }}": (
            "benchmark-evidence/regression/*",
        ),
        "sampler-diagnostics-${{ github.run_id }}-${{ github.run_attempt }}": (
            "benchmark-evidence/regression/*",
        ),
        "kurobako-results-${{ github.run_id }}-${{ github.run_attempt }}": (
            "benchmark-evidence/kurobako/*",
        ),
        "kurobako-diagnostics-${{ github.run_id }}-${{ github.run_attempt }}": (
            "benchmark-evidence/kurobako/*",
        ),
        "benchmark-page-${{ github.run_id }}-${{ github.run_attempt }}": (
            "benchmark-evidence/page/*",
        ),
        "benchmark-page-diagnostics-${{ github.run_id }}-${{ github.run_attempt }}": (
            "benchmark-evidence/page/*",
        ),
    },
    "cli.yml": {"cli-${{ matrix.platform.target }}": ("dist",)},
    "docs.yml": {
        "docs-wheel": ("dist/*.whl",),
        "docs-deploy-inputs": ("deploy-inputs/",),
    },
    "release-staging.yml": {
        "release-wheel-${{ matrix.platform.os }}-${{ matrix.platform.arch }}": (
            "dist",
        ),
        "release-staging-cargo-deny-${{ github.run_id }}": (
            "${{ runner.temp }}/cargo-deny.log",
            "${{ runner.temp }}/cargo-deny-metadata.json",
            "${{ runner.temp }}/cargo-deny-Cargo.lock",
            "${{ runner.temp }}/cargo-deny-deny.toml",
        ),
        "release-staging-evidence-${{ github.run_id }}-${{ github.run_attempt }}": (
            "${{ env.ATUNE_STAGE }}",
        ),
    },
    "rust.yml": {
        "live-nfs-${{ github.run_id }}-${{ github.run_attempt }}": (
            "live-environment.txt",
            "live-nfs-setup.log",
            "live-nfs.log",
        ),
        "live-nfs-diagnostics-${{ github.run_id }}-${{ github.run_attempt }}": (
            "live-environment.txt",
            "live-nfs-setup.log",
            "live-nfs.log",
        ),
        "gitleaks-evidence-${{ github.run_attempt }}": (
            "${{ runner.temp }}/gitleaks-metadata.json",
        ),
    },
    "sanitizer.yml": {
        "python-safety-${{ github.run_id }}-${{ github.run_attempt }}": (
            "${{ runner.temp }}/atune-python-safety-upload/",
        ),
    },
    "wheels.yml": {
        "wheel-abi3-${{ matrix.platform.os }}-${{ matrix.platform.arch }}": ("dist",),
        "sdist": ("dist",),
    },
}


def workflow(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def steps(path: Path) -> list[dict[str, Any]]:
    return [
        step for job in workflow(path)["jobs"].values() for step in job.get("steps", [])
    ]


def uploads(path: Path) -> list[dict[str, Any]]:
    return [step for step in steps(path) if step.get("uses", "").startswith(UPLOAD)]


def artifact_name_allowed(path: Path, name: str) -> bool:
    return name in ARTIFACT_NAMES.get(path.name, set())


def artifact_paths_allowed(path: Path, step: dict[str, Any]) -> bool:
    settings = step.get("with", {})
    name = settings.get("name", "")
    paths = tuple(
        line.strip()
        for line in str(settings.get("path", "")).splitlines()
        if line.strip()
    )
    expected_paths = ARTIFACT_PATHS.get(path.name, {}).get(name)
    return expected_paths is not None and paths == expected_paths


def configured_retention_days(path: Path, step: dict[str, Any]) -> int:
    raw = step.get("with", {}).get("retention-days")
    assert raw is not None, step.get("name")
    match = re.fullmatch(r"\$\{\{ env\.([A-Z0-9_]+) \}\}", str(raw))
    if match:
        raw = workflow(path).get("env", {}).get(match.group(1))
    return int(raw)


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_workflow_storage_is_bounded(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "Swatinem/rust-cache" not in text
    assert "actions/cache@" not in text
    assert "retain_outputs.sh" not in text
    assert "RUNNER_WORKSPACE" not in text
    for step in steps(path):
        assert "sccache" not in step.get("with", {}), step.get("name")
    for step in uploads(path):
        settings = step.get("with", {})
        name = settings.get("name", "")
        assert artifact_name_allowed(path, name), (path.name, step.get("name"), name)
        assert artifact_paths_allowed(path, step), (
            path.name,
            step.get("name"),
            settings.get("path"),
        )
        assert "*" not in name and "/" not in name
        if "diagnostics" in name:
            assert settings.get("if-no-files-found") == "warn"
            assert "failure()" in step.get("if", "") or "cancelled()" in step.get(
                "if", ""
            )
        else:
            assert settings.get("if-no-files-found") == "error"
        assert 1 <= configured_retention_days(path, step) <= 90
        assert settings.get("path"), step.get("name")


def test_docs_wheel_is_shared_with_optional_runtime_and_deploy_jobs() -> None:
    path = ROOT / ".github/workflows/docs.yml"
    parsed = workflow(path)
    docs_uploads = [
        step
        for step in uploads(path)
        if step.get("with", {}).get("name") == "docs-wheel"
    ]
    assert len(docs_uploads) == 1
    upload = docs_uploads[0]
    assert configured_retention_days(path, upload) == 1
    assert upload.get("with", {}).get("path") == "dist/*.whl"
    assert upload["with"]["overwrite"] is True
    deploy_upload = next(
        step
        for step in uploads(path)
        if step.get("with", {}).get("name") == "docs-deploy-inputs"
    )
    deploy_guard = deploy_upload.get("if", "")
    assert "github.event_name == 'release'" in deploy_guard
    assert "github.event_name == 'workflow_dispatch' && inputs.deploy" in deploy_guard
    assert deploy_upload["with"]["overwrite"] is True
    downloads = [
        step
        for job in parsed["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("actions/download-artifact@")
        and step.get("with", {}).get("name") == "docs-wheel"
    ]
    assert len(downloads) == 2  # optional Python job and deploy assembly


def test_pages_archive_and_deploy_use_the_same_attempt_scoped_name() -> None:
    docs = workflow(ROOT / ".github/workflows/docs.yml")
    deploy_steps = docs["jobs"]["deploy"]["steps"]
    upload = next(
        step
        for step in deploy_steps
        if step.get("uses", "").startswith("actions/upload-pages-artifact@")
    )
    deploy = next(
        step
        for step in deploy_steps
        if step.get("uses", "").startswith("actions/deploy-pages@")
    )
    artifact_name = "${{ env.PAGES_ARTIFACT_NAME }}"
    assert docs["jobs"]["deploy"]["env"]["PAGES_ARTIFACT_NAME"] == (
        "github-pages-${{ github.run_attempt }}"
    )
    assert upload["with"]["name"] == artifact_name
    assert deploy["with"]["artifact_name"] == artifact_name


def test_release_staging_retry_artifacts_are_overwritten_or_attempt_scoped() -> None:
    path = ROOT / ".github/workflows/release-staging.yml"
    parsed = workflow(path)
    for step in uploads(path):
        settings = step["with"]
        name = settings["name"]
        if name.startswith(("release-wheel-", "release-staging-cargo-deny-")):
            assert settings["overwrite"] is True
            assert "run_attempt" not in name
        else:
            assert name == (
                "release-staging-evidence-${{ github.run_id }}-${{ github.run_attempt }}"
            )
    assembly_steps = parsed["jobs"]["assemble"]["steps"]
    cargo_deny_download = next(
        step
        for step in assembly_steps
        if step.get("uses", "").startswith("actions/download-artifact@")
        and step.get("with", {})
        .get("name", "")
        .startswith("release-staging-cargo-deny-")
    )
    wheel_download = next(
        step
        for step in assembly_steps
        if step.get("uses", "").startswith("actions/download-artifact@")
        and step.get("with", {}).get("pattern") == "release-wheel-*"
    )
    assert cargo_deny_download["with"]["name"] == (
        "release-staging-cargo-deny-${{ github.run_id }}"
    )
    assert wheel_download["with"]["pattern"] == "release-wheel-*"


def test_non_consumed_evidence_is_attempt_scoped() -> None:
    for filename in ("bench.yml", "sanitizer.yml", "rust.yml"):
        for step in uploads(ROOT / ".github/workflows" / filename):
            settings = step["with"]
            assert "${{ github.run_attempt }}" in settings["name"]
            assert settings.get("overwrite") is not True


def test_artifact_allowlists_reject_unapproved_names_and_paths() -> None:
    docs = ROOT / ".github/workflows/docs.yml"
    assert artifact_name_allowed(docs, "docs-wheel")
    assert not artifact_name_allowed(docs, "workspace-dump")
    assert not artifact_paths_allowed(
        docs,
        {"with": {"name": "docs-wheel", "path": "**/*"}},
    )


def test_live_nfs_retains_success_and_failure_evidence_with_bounded_names() -> None:
    path = ROOT / ".github/workflows/rust.yml"
    live = workflow(path)["jobs"]["live"]
    retained = [
        step for step in live["steps"] if step.get("uses", "").startswith(UPLOAD)
    ]
    assert len(retained) == 2
    success, failure = retained
    assert success["if"] == "success()"
    assert failure["if"] == "failure()"
    assert (
        success["with"]["name"]
        == "live-nfs-${{ github.run_id }}-${{ github.run_attempt }}"
    )
    assert (
        failure["with"]["name"]
        == "live-nfs-diagnostics-${{ github.run_id }}-${{ github.run_attempt }}"
    )
    assert success["with"]["retention-days"] == 14
    assert failure["with"]["retention-days"] == 3
    assert success["with"]["path"] == failure["with"]["path"]
    assert set(success["with"]["path"].splitlines()) == {
        "live-environment.txt",
        "live-nfs-setup.log",
        "live-nfs.log",
    }


def test_secret_scan_uploads_only_successful_zero_finding_metadata() -> None:
    path = ROOT / ".github/workflows/rust.yml"
    parsed = workflow(path)
    job = parsed["jobs"]["secret_scan"]
    upload = next(
        step
        for step in job["steps"]
        if step.get("with", {}).get("name", "").startswith("gitleaks-evidence-")
    )
    assert upload.get("if") == "success()"
    assert upload["with"]["name"] == "gitleaks-evidence-${{ github.run_attempt }}"
    assert upload["with"]["path"] == "${{ runner.temp }}/gitleaks-metadata.json"
    scan = next(
        step
        for step in job["steps"]
        if step.get("name") == "scan every Git revision and the checked-out tree"
    )
    script = scan["run"]
    assert "--redact=100" in script
    assert "if findings:" in script
    assert '"findings": 0' in script


def test_wheel_artifact_names_bind_native_matrix_axes() -> None:
    path = ROOT / ".github/workflows/wheels.yml"
    wheel_uploads = [
        step
        for step in uploads(path)
        if step.get("with", {}).get("name", "").startswith("wheel-")
    ]
    assert len(wheel_uploads) == 1
    assert (
        wheel_uploads[0]["with"]["name"]
        == "wheel-abi3-${{ matrix.platform.os }}-${{ matrix.platform.arch }}"
    )
    assert wheel_uploads[0]["with"]["if-no-files-found"] == "error"
    assert wheel_uploads[0]["with"]["overwrite"] is True
    sdist_upload = next(
        step for step in uploads(path) if step.get("with", {}).get("name") == "sdist"
    )
    assert sdist_upload["with"]["overwrite"] is True
