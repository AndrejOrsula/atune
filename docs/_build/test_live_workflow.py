"""Static contracts for live, artifact, and supply-chain workflows."""

from __future__ import annotations

import ast
import copy
import itertools
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode
from yaml.resolver import BaseResolver

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/rust.yml"
RELEASE_WORKFLOW = ROOT / ".github/workflows/release-staging.yml"
WHEEL_WORKFLOW = ROOT / ".github/workflows/wheels.yml"
DOCS_WORKFLOW = ROOT / ".github/workflows/docs.yml"
SANITIZER_WORKFLOW = ROOT / ".github/workflows/sanitizer.yml"
SANITIZER_BUILDER = ROOT / ".github/release/build_python_safety_runtime.sh"
CONSUMER_TOOL = ROOT / ".github/release/stage_crate_consumers.py"
CONSUMERS = runpy.run_path(CONSUMER_TOOL)

WORKFLOW_FILES = tuple(sorted((ROOT / ".github/workflows").glob("*.yml")))
DISPATCH_ONLY_LIVE = "github.event_name == 'workflow_dispatch' && inputs.live_tier"
RELEASE_OR_DEFAULT_DISPATCH = (
    "github.event_name == 'release' || (github.event_name == 'workflow_dispatch' "
    "&& inputs.deploy && github.ref == format('refs/heads/{0}', "
    "github.event.repository.default_branch))"
)

# CI's reference interpreter, the final CPython 3.10 release.
REFERENCE_PYTHON = "3.10.22"
# setup-python's last CPython 3.10 asset for macOS arm64 and for Windows.
FINAL_BINARY_PYTHON = "3.10.11"
# The optional docs job and required X64 training check share this
# newer CPython; rust.yml also uses it for the advisory-scan helper.
PYTHON_312 = "3.12.16"
OPTIONAL_PYTHON_JOB = "python-3-12"
SETUP_PYTHON = "actions/setup-python@"

EXPECTED_WHEEL_PLATFORMS: list[tuple[Any, ...]] = [
    (
        "ubuntu-24.04",
        "linux",
        "x86_64",
        "x86_64-unknown-linux-gnu",
        "2_17",
        REFERENCE_PYTHON,
    ),
    (
        "ubuntu-24.04-arm",
        "linux",
        "aarch64",
        "aarch64-unknown-linux-gnu",
        "2_17",
        REFERENCE_PYTHON,
    ),
    (
        "macos-15-intel",
        "macos",
        "x86_64",
        "x86_64-apple-darwin",
        "",
        REFERENCE_PYTHON,
    ),
    (
        "macos-15",
        "macos",
        "aarch64",
        "aarch64-apple-darwin",
        "",
        FINAL_BINARY_PYTHON,
    ),
    (
        "windows-2022",
        "windows",
        "x64",
        "x86_64-pc-windows-msvc",
        "",
        FINAL_BINARY_PYTHON,
    ),
]
EXPECTED_STAGING_PREFLIGHT: list[tuple[Any, str, str]] = [
    ("ubuntu-24.04", "linux-x86_64", "1.92.0"),
    ("ubuntu-24.04", "linux-x86_64", "1.100.0"),
    ("ubuntu-24.04-arm", "linux-aarch64", "1.92.0"),
    ("ubuntu-24.04-arm", "linux-aarch64", "1.100.0"),
    ("macos-15-intel", "macos-x86_64", "1.92.0"),
    ("macos-15-intel", "macos-x86_64", "1.100.0"),
    ("macos-15", "macos-aarch64", "1.92.0"),
    ("macos-15", "macos-aarch64", "1.100.0"),
    ("windows-2022", "windows-x86_64", "1.92.0"),
    ("windows-2022", "windows-x86_64", "1.100.0"),
]

HOSTED_RUNNERS = frozenset(
    {
        "ubuntu-24.04",
        "ubuntu-24.04-arm",
        "macos-15-intel",
        "macos-15",
        "windows-2022",
    }
)


def matrix_rows(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand the workflow's declared matrix rows for selector resolution."""

    matrix = job.get("strategy", {}).get("matrix", {})
    if "include" in matrix:
        return list(matrix["include"])
    axes = {key: value for key, value in matrix.items() if key != "exclude"}
    if not axes:
        return [{}]
    names = tuple(axes)
    rows = [
        dict(zip(names, values, strict=True))
        for values in itertools.product(*(axes[name] for name in names))
    ]
    excludes = matrix.get("exclude", [])
    return [
        row
        for row in rows
        if not any(
            all(row.get(key) == value for key, value in excluded.items())
            for excluded in excludes
        )
    ]


def resolve_runner(job: dict[str, Any], row: dict[str, Any] | None = None) -> str:
    """Resolve a scalar `runs-on` or a matrix reference for one matrix row."""

    selector = job["runs-on"]
    assert isinstance(
        selector, str
    ), f"runner must be one fixed hosted label: {selector!r}"
    context = row or {}

    def replace(match: re.Match[str]) -> str:
        value: Any = context
        for part in match.group(1).split("."):
            assert isinstance(value, dict) and part in value, match.group(0)
            value = value[part]
        return str(value)

    resolved = re.sub(r"\$\{\{\s*matrix\.([^} ]+)\s*\}\}", replace, selector)
    assert "${{" not in resolved, f"unresolved runner selector: {selector!r}"
    assert resolved in HOSTED_RUNNERS, f"unapproved hosted runner: {resolved!r}"
    return resolved


class UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects silently overwritten mapping keys."""


def construct_unique_mapping(
    loader: UniqueKeyLoader, node: MappingNode, deep: bool = False
) -> dict[Any, Any]:
    """Construct one mapping after proving every key is unique."""

    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


UniqueKeyLoader.add_constructor(
    BaseResolver.DEFAULT_MAPPING_TAG, construct_unique_mapping
)


def live_job() -> dict[str, Any]:
    """Return the live job from the checked-in workflow."""

    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return parsed["jobs"]["live"]


def unique_step(steps: list[dict[str, Any]], predicate: Any) -> dict[str, Any]:
    matches = [step for step in steps if predicate(step)]
    assert len(matches) == 1
    return matches[0]


def step_with_run(job: dict[str, Any], text: str) -> dict[str, Any]:
    return unique_step(job["steps"], lambda step: text in step.get("run", ""))


def test_workflows_have_no_duplicate_yaml_keys() -> None:
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)


def test_embedded_python_in_workflows_parses() -> None:
    heredoc = re.compile(r"<<'(?P<delimiter>[A-Z][A-Z0-9_]*)'")
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in parsed.get("jobs", {}).items():
            for step in job.get("steps", []):
                lines = step.get("run", "").splitlines()
                cursor = 0
                while cursor < len(lines):
                    match = heredoc.search(lines[cursor])
                    if match is None:
                        cursor += 1
                        continue
                    delimiter = match.group("delimiter")
                    start = cursor + 1
                    cursor = start
                    while cursor < len(lines) and lines[cursor] != delimiter:
                        cursor += 1
                    assert cursor < len(lines), (
                        f"{path}:{job_name}:{step.get('name')} has an "
                        f"unterminated {delimiter} heredoc"
                    )
                    source = "\n".join(lines[start:cursor]) + "\n"
                    ast.parse(
                        source,
                        filename=f"{path}:{job_name}:{step.get('name')}",
                    )
                    cursor += 1


def release_portable_step(name: str) -> dict[str, Any]:
    """Return one uniquely named portable release-check step."""

    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    matches = [
        step
        for step in parsed["jobs"]["release_portable"]["steps"]
        if step.get("name") == name
    ]
    assert len(matches) == 1
    return matches[0]


def test_cli_example_preflight_uses_the_real_script_and_fails_closed(
    tmp_path: Path,
) -> None:
    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = parsed["jobs"]["release_portable"]["steps"]
    preflight = release_portable_step("Check that CLI examples can run")
    assert preflight["timeout-minutes"] == 1
    script = preflight["run"]
    for required in (
        "test -x /bin/sh",
        "command -v awk",
        "awk 'BEGIN {",
        "./examples/cli/thermostat.sh --kp=0.18 --ki=0.0064 2>&1",
        "value != value",
    ):
        assert required in script
    preflight_index = steps.index(preflight)
    cargo_test_index = next(
        index for index, step in enumerate(steps) if step.get("name") == "cargo test"
    )
    assert preflight_index < cargo_test_index

    def run_preflight(path: str) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment["PATH"] = path
        return subprocess.run(
            ["/bin/bash", "-c", script],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    success = run_preflight(os.environ.get("PATH", ""))
    assert success.returncode == 0, success.stdout + success.stderr
    assert "thermostat_objective=" in success.stdout

    missing_awk = tmp_path / "missing-awk"
    missing_awk.mkdir()
    missing = run_preflight(str(missing_awk))
    assert missing.returncode != 0
    assert "awk is unavailable on PATH" in missing.stderr

    broken_awk = tmp_path / "broken-awk"
    broken_awk.mkdir()
    (broken_awk / "awk").symlink_to("/bin/false")
    broken = run_preflight(str(broken_awk))
    assert broken.returncode != 0
    assert f"awk={broken_awk / 'awk'}" in broken.stdout
    assert "awk expression failed" in broken.stderr


@pytest.mark.parametrize("preflight", [False, True])
def test_cli_example_machine_numbers_ignore_inherited_locale(
    tmp_path: Path, preflight: bool
) -> None:
    real_awk = shutil.which("awk")
    assert real_awk is not None, "the executable CLI example requires awk"
    # Exercise the real script and workflow with an awk boundary that requires
    # a portable machine-number locale. No host-specific locale installation
    # is needed to detect missing normalization in either entry point.
    awk = tmp_path / "awk"
    awk.write_text(
        "#!/bin/sh\n"
        'if [ "${LC_ALL:-}" != C ]; then\n'
        "  echo 'machine-number locale was not selected' >&2\n"
        "  exit 91\n"
        "fi\n"
        f'exec {shlex.quote(real_awk)} "$@"\n',
        encoding="utf-8",
    )
    awk.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        PATH=f"{tmp_path}{os.pathsep}{environment.get('PATH', '')}",
        LC_ALL="C.utf8",
        POSIXLY_CORRECT="1",
    )
    if preflight:
        command = [
            "/bin/bash",
            "-c",
            release_portable_step("Check that CLI examples can run")["run"],
        ]
    else:
        command = [
            str(ROOT / "examples/cli/thermostat.sh"),
            "--kp=0.18",
            "--ki=0.0064",
        ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = "thermostat_objective=1.285804" if preflight else "1.285804"
    assert result.stdout.strip().splitlines()[-1] == expected


def test_nfs_live_test_pipeline_cannot_hide_a_cargo_failure() -> None:
    job = live_job()
    assert job["if"] == DISPATCH_ONLY_LIVE
    assert job["runs-on"] == "ubuntu-24.04"
    [integration] = [
        step
        for step in job["steps"]
        if "cargo test --locked -p atune_core --test journal_nfs" in step.get("run", "")
    ]
    script = integration["run"]
    assert "set -euo pipefail" in script
    assert (
        "cargo test --locked -p atune_core --test journal_nfs -- --ignored --exact nfs_real_filesystem_contention --show-output"
        in script
    )
    assert "--nocapture" not in script
    assert "cargo_status=$?" in script
    assert 'test "$cargo_status" -eq 0 || exit "$cargo_status"' in script
    assert "exit_code=%s" in script
    assert "nfs_real_filesystem_contention ... ok" in script
    assert "1 passed; 0 failed; 0 ignored; 0 measured" in script


def test_nfs_setup_provisions_a_localhost_nfs_v4_mount() -> None:
    script = step_with_run(live_job(), "apt-get install")["run"]
    for required in (
        "nfs-kernel-server",
        "nfs-common",
        "127.0.0.1(rw,sync,no_subtree_check,root_squash,fsid=0)",
        "sudo systemctl start nfs-kernel-server",
        'sudo mount -t nfs4 -o vers=4.2,proto=tcp,port=2049 127.0.0.1:/ "$mount_dir"',
        "findmnt --raw --target",
        'printf \'ATUNE_NFS_DIR=%s\\n\' "$mount_dir" >> "$GITHUB_ENV"',
        "tee live-nfs-setup.log",
    ):
        assert required in script


def test_nfs_verification_checks_mount_type_source_and_version() -> None:
    verification = step_with_run(live_job(), "tee live-environment.txt")
    script = verification["run"]
    assert 'test "$nfs_type" = nfs4' in script
    assert "127.0.0.1:/*" in script
    assert "vers=4.2" in script
    assert '"$ATUNE_NFS_DIR"' in script


def test_nfs_cleanup_is_always_run_and_owned() -> None:
    cleanup = step_with_run(live_job(), "sudo umount")
    script = cleanup["run"]
    assert cleanup["if"] == "always()"
    assert 'if [ -e "$ownership_marker" ]; then' in script
    assert "sudo rm -- /etc/exports.d/atune.exports" in script
    assert "sudo rm -r --one-file-system -- /srv/atune-nfs" in script
    assert "test ! -e /srv/atune-nfs" in script
    assert 'rm -- "$ownership_marker"' in script
    cleanup_lines = [line.strip() for line in script.splitlines()]
    unmount = cleanup_lines.index('sudo umount "$mount_dir"')
    unexport = cleanup_lines.index("sudo exportfs -u '127.0.0.1:/srv/atune-nfs'")
    remove_export = cleanup_lines.index(
        "sudo rm -r --one-file-system -- /srv/atune-nfs"
    )
    assert unmount < unexport < remove_export


@pytest.mark.parametrize(
    ("outcome", "retention_days", "missing"),
    [("success()", 14, "error"), ("failure()", 3, "warn")],
    ids=["success-requires-complete-evidence", "failure-keeps-diagnostics"],
)
def test_nfs_artifact_retention_matches_workflow_outcome(
    outcome: str, retention_days: int, missing: str
) -> None:
    upload = unique_step(
        live_job()["steps"],
        lambda step: step.get("if") == outcome
        and "live-nfs.log" in step.get("with", {}).get("path", ""),
    )
    assert set(upload["with"]["path"].splitlines()) == {
        "live-environment.txt",
        "live-nfs-setup.log",
        "live-nfs.log",
    }
    assert upload["with"]["retention-days"] == retention_days
    assert upload["with"]["if-no-files-found"] == missing


def test_nfs_setup_creates_and_tracks_its_export_before_writing() -> None:
    setup = step_with_run(live_job(), "apt-get install")
    steps = live_job()["steps"]
    lines = [line.strip() for line in setup["run"].splitlines()]
    for line in (
        "export_file=/etc/exports.d/atune.exports",
        'ownership_marker="$RUNNER_TEMP/atune-nfs-owned"',
        'test ! -e "$export_file"',
        'test ! -e "$ownership_marker"',
        'touch "$ownership_marker"',
        "sudo install -d -m 0755 /etc/exports.d",
        'sudo tee "$export_file"',
    ):
        assert any(line in candidate for candidate in lines)
    assert lines.index('test ! -e "$export_file"') < lines.index(
        'touch "$ownership_marker"'
    )
    assert lines.index('test ! -e "$ownership_marker"') < lines.index(
        'touch "$ownership_marker"'
    )
    export_write = next(
        index for index, line in enumerate(lines) if 'sudo tee "$export_file"' in line
    )
    assert (
        lines.index('touch "$ownership_marker"')
        < lines.index("sudo install -d -m 0755 /etc/exports.d")
        < export_write
    )

    cleanup = next(step for step in steps if "umount" in step.get("run", ""))
    cleanup_lines = [line.strip() for line in cleanup["run"].splitlines()]
    assert 'if [ -e "$ownership_marker" ]; then' in cleanup_lines
    assert "sudo rm -- /etc/exports.d/atune.exports" in cleanup_lines
    assert 'rm -- "$ownership_marker"' in cleanup_lines
    assert cleanup_lines.index(
        "sudo rm -- /etc/exports.d/atune.exports"
    ) < cleanup_lines.index('rm -- "$ownership_marker"')


def test_every_workflow_tee_pipeline_enables_pipefail() -> None:
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in parsed.get("jobs", {}).items():
            for step in job.get("steps", []):
                script = step.get("run", "")
                if "| tee" in script:
                    assert "pipefail" in script, (
                        f"{path}:{job_name}:{step.get('name')} can hide the "
                        "producer's failure behind tee"
                    )


def test_every_external_action_uses_an_immutable_commit() -> None:
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in parsed.get("jobs", {}).items():
            for step in job.get("steps", []):
                action = step.get("uses", "")
                if not action or action.startswith(("./", "docker://")):
                    continue
                reference = action.rsplit("@", maxsplit=1)[-1]
                assert re.fullmatch(
                    r"[0-9a-f]{40}", reference
                ), f"{path}:{job_name}:{action} is not commit-pinned"


def test_every_workflow_job_resolves_only_to_fixed_hosted_labels() -> None:
    expected_files = {
        "bench.yml",
        "cli.yml",
        "crates.yml",
        "docs.yml",
        "release-staging.yml",
        "rust.yml",
        "sanitizer.yml",
        "wheels.yml",
    }
    assert {path.name for path in WORKFLOW_FILES} == expected_files
    for path in WORKFLOW_FILES:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        triggers = parsed.get("on", parsed.get(True, {}))
        assert "pull_request_target" not in triggers
        for job_name, job in parsed["jobs"].items():
            rows = matrix_rows(job)
            for row in rows:
                try:
                    resolved = resolve_runner(job, row)
                except AssertionError as error:
                    raise AssertionError(f"{path}:{job_name}:{row}: {error}") from error
                assert resolved in HOSTED_RUNNERS
            assert "live_runner" not in str(
                job
            ), f"{path}:{job_name} accepts a runner input"

    rust = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = rust.get("on", rust.get(True, {}))
    assert "live_runner" not in str(triggers)
    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(dispatch_inputs) == {"live_tier"}
    assert dispatch_inputs["live_tier"]["type"] == "boolean"
    assert dispatch_inputs["live_tier"]["default"] is False
    assert resolve_runner(rust["jobs"]["release_gate"]) == "ubuntu-24.04"
    assert resolve_runner(rust["jobs"]["release_portable"]) == "ubuntu-24.04-arm"

    expected_runner = {
        "linux-x86_64": "ubuntu-24.04",
        "linux-aarch64": "ubuntu-24.04-arm",
        "macos-x86_64": "macos-15-intel",
        "macos-aarch64": "macos-15",
        "windows-x86_64": "windows-2022",
    }
    for path, job_name, os_key in (
        (RELEASE_WORKFLOW, "preflight", "os"),
        (RELEASE_WORKFLOW, "wheel_stage", "os"),
        (WHEEL_WORKFLOW, "abi3-wheels", "os"),
    ):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        job = workflow["jobs"][job_name]
        for row in matrix_rows(job):
            platform = row.get("platform", row)
            target = platform[os_key]
            if job_name != "preflight":
                architecture = {
                    "x64": "x86_64",
                    "x86_64": "x86_64",
                    "aarch64": "aarch64",
                }[platform["arch"]]
                target = f"{target}-{architecture}"
            assert resolve_runner(job, row) == expected_runner[target]


@pytest.mark.parametrize(
    "selector",
    [
        ["self-hosted", "Linux", "X64"],
        "ubuntu-latest",
        "${{ inputs.live_runner }}",
        {"group": "private-linux", "labels": ["Linux", "X64"]},
    ],
)
def test_runner_contract_rejects_private_and_floating_selectors(selector: Any) -> None:
    with pytest.raises(AssertionError):
        resolve_runner({"runs-on": selector})


def test_linux_wheel_builders_require_docker() -> None:
    for path, job_name in (
        (RELEASE_WORKFLOW, "wheel_stage"),
        (WHEEL_WORKFLOW, "abi3-wheels"),
    ):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        job = workflow["jobs"][job_name]
        for row in matrix_rows(job):
            platform = row.get("platform", row)
            if platform["os"] == "linux":
                assert platform["manylinux"] == "2_17"
                assert platform["target"].startswith(
                    "x86_64-" if platform["arch"] == "x86_64" else "aarch64-"
                )


def test_pull_request_jobs_require_same_repository_heads() -> None:
    for path in WORKFLOW_FILES:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        triggers = parsed.get("on", parsed.get(True, {}))
        if not isinstance(triggers, dict) or "pull_request" not in triggers:
            continue
        assert parsed.get("permissions") == {"contents": "read"}, path
        for job_name, job in parsed["jobs"].items():
            condition = " ".join(str(job.get("if", "")).split())
            permissions = job.get("permissions", {})
            if any(value == "write" for value in permissions.values()):
                assert condition == RELEASE_OR_DEFAULT_DISPATCH, (
                    f"{path}:{job_name} can grant write access on a fork PR: "
                    f"{condition!r}"
                )
            assert "pull_request_target" not in str(job)
            assert (
                "head.repo.full_name == github.repository" not in condition
            ), f"{path}:{job_name} blocks read-only fork PR validation"


def test_staging_advisory_evidence_names_revision_and_policy_inputs() -> None:
    parsed = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    steps = parsed["jobs"]["deny"]["steps"]
    run = next(
        step["run"]
        for step in steps
        if step.get("name") == "run fresh cargo-deny and record evidence"
    )
    for required in (
        "advisory_revision",
        "advisory_remote",
        "cargo_lock_sha256",
        "deny_config_sha256",
    ):
        assert required in run

    retained = next(
        step["with"]["path"]
        for step in steps
        if step.get("name") == "retain cargo-deny evidence"
    )
    assert "cargo-deny-Cargo.lock" in retained
    assert "cargo-deny-deny.toml" in retained


def test_rust_dependency_inventory_uses_a_pinned_tool() -> None:
    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert parsed["env"]["CARGO_MACHETE"] == "0.10.1"
    steps = parsed["jobs"]["deny"]["steps"]
    install = next(
        step["run"]
        for step in steps
        if step.get("name") == "install the pinned cargo-machete"
    )
    assert install == (
        "bash .github/release/install_pinned_tool.sh "
        '"$RUNNER_TEMP/atune-ci-tools" cargo-machete "$CARGO_MACHETE"'
    )
    run = next(
        step["run"]
        for step in steps
        if step.get("name") == "no unexplained unused dependency"
    )
    assert run == "cargo machete"


def test_secret_scan_is_pinned_redacted_and_covers_full_history() -> None:
    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert parsed["env"]["GITLEAKS_VERSION"] == "8.30.1"
    for pin in ("GITLEAKS_LINUX_X64_SHA256", "GITLEAKS_LINUX_ARM64_SHA256"):
        assert re.fullmatch(r"[0-9a-f]{64}", parsed["env"][pin])
    job = parsed["jobs"]["secret_scan"]
    checkout = next(
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["fetch-depth"] == 0
    install = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "install checksum-pinned gitleaks"
    )
    for required in (
        'X64) platform=linux_x64; expected_sha256="$GITLEAKS_LINUX_X64_SHA256"',
        'ARM64) platform=linux_arm64; expected_sha256="$GITLEAKS_LINUX_ARM64_SHA256"',
        'test "$actual_sha256" = "$expected_sha256"',
        "GITLEAKS_ARCHIVE_SHA256=",
    ):
        assert required in install
    scan = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "scan every Git revision and the checked-out tree"
    )
    for required in (
        "git rev-list --all",
        'test -z "$(git status --porcelain)"',
        "--redact=100",
        "--log-opts=--all",
        '"$tool" dir',
        "commit_set_sha256",
        "ignore_sha256",
        '"findings": 0',
    ):
        assert required in scan
    retained = next(
        step
        for step in job["steps"]
        if step.get("name") == "retain successful redacted secret-scan evidence"
    )
    assert retained["if"] == "success()"
    assert retained["uses"].startswith("actions/upload-artifact@")
    assert retained["with"]["name"] == "gitleaks-evidence-${{ github.run_attempt }}"
    assert retained["with"]["path"] == "${{ runner.temp }}/gitleaks-metadata.json"
    assert retained["with"]["retention-days"] == 3


def test_staging_and_release_wheel_matrices_match() -> None:
    def platforms(path: Path, job: str) -> list[tuple[Any, ...]]:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        return [
            tuple(
                platform[key]
                for key in ("runner", "os", "arch", "target", "manylinux", "python")
            )
            for platform in parsed["jobs"][job]["strategy"]["matrix"]["platform"]
        ]

    assert platforms(RELEASE_WORKFLOW, "wheel_stage") == EXPECTED_WHEEL_PLATFORMS
    assert platforms(WHEEL_WORKFLOW, "abi3-wheels") == EXPECTED_WHEEL_PLATFORMS

    parsed = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    preflight = parsed["jobs"]["preflight"]["strategy"]["matrix"]["include"]
    assert [
        (row["runner"], row["os"], row["rust"]) for row in preflight
    ] == EXPECTED_STAGING_PREFLIGHT


def test_staging_paths_share_one_checkout_external_root() -> None:
    parsed = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    assemble = parsed["jobs"]["assemble"]
    assert assemble["env"]["ATUNE_STAGE"] == "${{ github.workspace }}-release-staging"
    # upload-artifact refuses any path containing `.` or `..` segments.
    assert ".." not in assemble["env"]["ATUNE_STAGE"]
    assert ".." not in assemble["env"]["CARGO_TARGET_DIR"]
    create = next(
        step["run"]
        for step in assemble["steps"]
        if step.get("name") == "create disposable staging root"
    )
    assert 'stage="$ATUNE_STAGE"' in create
    assert 'test ! -e "$stage"' in create
    assert "RUNNER_TEMP/atune-release-staging" not in create

    path_values = [step.get("with", {}).get("path", "") for step in assemble["steps"]]
    assert "${{ env.ATUNE_STAGE }}/cargo-deny" in path_values
    assert "${{ env.ATUNE_STAGE }}/wheel-inputs" in path_values
    assert "${{ env.ATUNE_STAGE }}" in path_values


def plugin_package_metadata() -> dict[str, Any]:
    """Resolved fields inherited by the checked-in plugin manifest."""

    return {
        "name": "atune_plugin_example",
        "version": "0.1.0",
        "authors": ["Test Author <test@example.invalid>"],
        "edition": "2024",
        "rust_version": "1.92",
        "license": "Apache-2.0 OR MIT",
        "repository": "https://example.invalid/atune",
    }


def generated_plugin_consumer(tmp_path: Path) -> Path:
    """Create all staged consumer layouts around fake extracted packages."""

    packages = tmp_path / "packages"
    for name in ("atune_core", "atune_derive", "atune", "atune_cli"):
        package = packages / f"{name}-0.1.0"
        package.mkdir(parents=True)
        (package / "Cargo.toml").write_text(f"# staged {name}\n", encoding="utf-8")
    consumers = tmp_path / "consumers"
    CONSUMERS["create_consumers"](consumers, packages, ROOT, plugin_package_metadata())
    return consumers / "atune-plugin-example-packaged-core"


def plugin_cargo_metadata(consumer: Path) -> dict[str, Any]:
    """Cargo metadata shape for the isolated no-default-features consumer."""

    plugin_manifest = (consumer / "crates/atune_plugin_example/Cargo.toml").resolve()
    core_manifest = (consumer / "crates/atune_core/Cargo.toml").resolve()
    return {
        "packages": [
            {
                "name": "atune_plugin_example",
                "id": "path+file:///consumer#atune_plugin_example@0.1.0",
                "source": None,
                "manifest_path": str(plugin_manifest),
                "dependencies": [
                    {
                        "name": "atune_core",
                        "source": None,
                        "uses_default_features": False,
                        "features": [],
                        "path": str(core_manifest.parent),
                    }
                ],
            },
            {
                "name": "atune_core",
                "id": "path+file:///consumer#atune_core@0.1.0",
                "source": None,
                "manifest_path": str(core_manifest),
                "dependencies": [],
            },
        ],
        "resolve": {
            "nodes": [
                {
                    "id": "path+file:///consumer#atune_plugin_example@0.1.0",
                    "features": [],
                },
                {
                    "id": "path+file:///consumer#atune_core@0.1.0",
                    "features": [],
                },
            ]
        },
    }


def test_staged_plugin_consumer_uses_real_source_and_packaged_core(
    tmp_path: Path,
) -> None:
    consumer = generated_plugin_consumer(tmp_path)
    source = ROOT / "crates/atune_plugin_example"
    staged = consumer / "crates/atune_plugin_example"
    assert (staged / "Cargo.toml").read_bytes() == (source / "Cargo.toml").read_bytes()
    assert (staged / "src/lib.rs").read_bytes() == (source / "src/lib.rs").read_bytes()
    assert CONSUMERS["source_tree_sha256"](staged) == CONSUMERS["source_tree_sha256"](
        source
    )
    assert (consumer / "crates/atune_core/Cargo.toml").read_text(
        encoding="utf-8"
    ) == "# staged atune_core\n"
    assert "default-features = false" in (staged / "Cargo.toml").read_text(
        encoding="utf-8"
    )
    root_manifest = (consumer / "Cargo.toml").read_text(encoding="utf-8")
    assert 'members = ["crates/atune_plugin_example"]' in root_manifest
    assert 'exclude = ["crates/atune_core"]' in root_manifest
    assert root_manifest.endswith(CONSUMERS["lint_sections"](ROOT / "Cargo.toml"))


def test_plugin_consumer_validation_rejects_feature_leakage(tmp_path: Path) -> None:
    consumer = generated_plugin_consumer(tmp_path)
    source = ROOT / "crates/atune_plugin_example"
    (consumer / "Cargo.lock").write_text("# generated lock\n", encoding="utf-8")
    metadata = plugin_cargo_metadata(consumer)
    evidence = CONSUMERS["validate_plugin_metadata"](consumer, source, metadata)
    assert evidence["resolved_atune_core_features"] == []
    assert evidence["atune_core_default_features"] is False
    assert evidence["source_tree_files"] == len(CONSUMERS["source_files"](source))

    leaked = copy.deepcopy(metadata)
    leaked["resolve"]["nodes"][1]["features"] = ["default", "system"]
    with pytest.raises(ValueError, match="features are not empty"):
        CONSUMERS["validate_plugin_metadata"](consumer, source, leaked)

    defaulted = copy.deepcopy(metadata)
    defaulted["packages"][0]["dependencies"][0]["uses_default_features"] = True
    with pytest.raises(ValueError, match="enables default features"):
        CONSUMERS["validate_plugin_metadata"](consumer, source, defaulted)


def test_release_staging_runs_packaged_core_plugin_build_and_tests() -> None:
    parsed = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    script = next(
        step["run"]
        for step in parsed["jobs"]["assemble"]["steps"]
        if step.get("name") == "consume staged crate archives in external consumers"
    )
    for required in (
        ".github/release/stage_crate_consumers.py create",
        "atune-plugin-example-packaged-core",
        ".github/release/stage_crate_consumers.py validate-plugin",
        "cargo build --locked --package atune_plugin_example",
        "cargo test --locked --package atune_plugin_example",
        'CARGO_TARGET_DIR="$plugin_target"',
        "plugin-consumer-Cargo.lock",
        "retained plugin consumer lockfile hash mismatch",
        'plugin["tests_passed"] = True',
    ):
        assert required in script


def test_docs_lifecycle_checks_select_the_installed_wheel_interpreter(
    tmp_path: Path,
) -> None:
    parsed = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())
    script = next(
        step["run"]
        for step in parsed["jobs"]["build"]["steps"]
        if step.get("name") == "the resolver's and the hook's tests"
    )
    fake_bin = tmp_path / "tools with spaces"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text('#!/bin/sh\nprintf "%s\\n" "$ATUNE_TEST_PYTHON"\n')
    fake_uv.chmod(0o755)
    wheel_venv = tmp_path / "wheel environment"
    env = dict(os.environ)
    env.pop("ATUNE_TEST_PYTHON", None)
    env.pop("LD_PRELOAD", None)
    env.update(PATH=f"{fake_bin}{os.pathsep}{env['PATH']}", VIRTUAL_ENV=str(wheel_venv))
    result = subprocess.run(
        ["bash", "-eu", "-c", script],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(wheel_venv / "bin/python")
    assert "pytest docs/_build -q" in script


def test_docs_python_examples_do_not_install_the_training_lock() -> None:
    """The 3.10 docs job runs examples; required X64 check owns training."""
    parsed = yaml.safe_load(DOCS_WORKFLOW.read_text())
    steps = parsed["jobs"]["build"]["steps"]
    install = next(
        step
        for step in steps
        if step.get("name") == "install optional Python example dependencies"
    )
    gate = next(
        step for step in steps if step.get("name") == "Python examples run (check 11)"
    )

    assert "python-adoption-requirements.txt" in install["run"]
    assert "python-callback-requirements.txt" not in install["run"]
    assert (
        'python -m pytest examples/python -q -k "not cpu_training_example"'
        in gate["run"]
    )


def test_docs_jobs_create_distinct_venvs_without_replacing_runner_temp_files(
    tmp_path: Path,
) -> None:
    parsed = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())
    build_steps = parsed["jobs"]["build"]["steps"]
    deploy_steps = parsed["jobs"]["deploy"]["steps"]
    build = next(
        step["run"]
        for step in build_steps
        if step.get("name") == "one virtualenv, on PATH for every later step"
    )
    deploy = next(
        step["run"]
        for step in deploy_steps
        if step.get("name")
        == "install the wheel and the documentation build's Python tools"
    )
    python_version = parsed["env"]["PYTHON_VERSION"]
    assert python_version == REFERENCE_PYTHON
    # Use the test interpreter's base installation for setup-python's shared prefix.
    python_location = sys.base_prefix
    test_python_version = sys.version.split()[0]

    # The deploy step installs dependencies after creating the environment.
    # Run its actual setup prefix so this regression never resolves or fetches
    # the workflow's global documentation dependencies.
    deploy_lines = deploy.splitlines()
    install_line = next(
        index for index, line in enumerate(deploy_lines) if "uv pip install" in line
    )
    setup_scripts = [build, "\n".join(deploy_lines[:install_line])]
    for script in (build, deploy):
        assert 'uv venv --python "$pythonLocation/bin/python3"' in script
        assert 'export VIRTUAL_ENV="$docs_venv"' in script
        assert 'echo "$docs_venv/bin" >> "$GITHUB_PATH"' in script
    assert deploy.count("uv pip install") == 2
    assert deploy.index('export VIRTUAL_ENV="$docs_venv"') < deploy.index(
        "uv pip install"
    )
    assert 'VIRTUAL_ENV="$RUNNER_TEMP/venv"' not in deploy

    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    old_venv = runner_temp / "venv"
    old_venv.mkdir()
    sentinel = old_venv / "sentinel"
    sentinel.write_text("preserve me", encoding="utf-8")
    github_env = tmp_path / "github env"
    github_path = tmp_path / "github path"
    github_env.write_text("", encoding="utf-8")
    github_path.write_text("", encoding="utf-8")

    allocated: list[str] = []
    for script in setup_scripts:
        environment = os.environ.copy()
        environment.pop("LD_PRELOAD", None)
        environment.pop("VIRTUAL_ENV", None)
        environment.pop("UV_VENV_CLEAR", None)
        environment.update(
            RUNNER_TEMP=str(runner_temp),
            GITHUB_ENV=str(github_env),
            GITHUB_PATH=str(github_path),
            pythonLocation=python_location,
            UV_PYTHON_DOWNLOADS="never",
        )
        result = subprocess.run(
            ["bash", "-eu", "-c", script],
            env=environment,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"Python {test_python_version}" in result.stdout

    assert sentinel.read_text(encoding="utf-8") == "preserve me"
    for line in github_env.read_text(encoding="utf-8").splitlines():
        if line.startswith("VIRTUAL_ENV="):
            allocated.append(line.partition("=")[2])
    assert len(allocated) == 2
    assert allocated[0] != allocated[1]
    assert all(Path(path).is_absolute() for path in allocated)
    assert all((Path(path) / "bin/python").is_file() for path in allocated)
    for path in allocated:
        interpreter = Path(path) / "bin/python"
        result = subprocess.run(
            [
                str(interpreter),
                "-c",
                "import sys; print(sys.prefix); print(sys.version.split()[0])",
            ],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [path, test_python_version]
    assert github_path.read_text(encoding="utf-8").splitlines() == [
        f"{path}/bin" for path in allocated
    ]


def setup_python_pins() -> list[tuple[str, str, str, dict[str, Any]]]:
    """Resolve every setup-python selector to (workflow, job, version, platform)."""

    pins: list[tuple[str, str, str, dict[str, Any]]] = []
    for path in WORKFLOW_FILES:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in parsed["jobs"].items():
            env = {**parsed.get("env", {}), **job.get("env", {})}
            for step in job.get("steps", []):
                if not step.get("uses", "").startswith(SETUP_PYTHON):
                    continue
                selector = str(step["with"]["python-version"])
                if selector == "${{ matrix.platform.python }}":
                    for platform in job["strategy"]["matrix"]["platform"]:
                        pins.append((path.name, job_name, platform["python"], platform))
                    continue
                match = re.fullmatch(r"\$\{\{ env\.(\w+) \}\}", selector)
                version = env[match.group(1)] if match else selector
                pins.append((path.name, job_name, version, {}))
    return pins


def test_every_setup_python_selects_the_reference_interpreter() -> None:
    pins = setup_python_pins()
    assert len(pins) >= 20, pins
    python_312 = [(path, job) for path, job, pin, _ in pins if pin == PYTHON_312]
    # The docs leg, required X64 training interpreter, and
    # advisory-scan tool interpreter.
    assert python_312 == [
        ("docs.yml", OPTIONAL_PYTHON_JOB),
        ("rust.yml", "release_gate"),
        ("rust.yml", "deny"),
    ]
    for path, job, version, platform in pins:
        if version == FINAL_BINARY_PYTHON:
            assert (platform.get("os"), platform.get("arch")) in {
                ("macos", "aarch64"),
                ("windows", "x64"),
            }, (path, job, platform)
        elif version != PYTHON_312:
            assert version == REFERENCE_PYTHON, (path, job, version)

    for path in WORKFLOW_FILES:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        scopes = [parsed.get("env", {})]
        scopes.extend(job.get("env", {}) for job in parsed["jobs"].values())
        for scope in scopes:
            for key, value in scope.items():
                if key == "OPTIONAL_PYTHON_VERSION":
                    assert (path.name, value) == ("docs.yml", PYTHON_312)
                elif key.endswith("PYTHON_VERSION"):
                    assert value == REFERENCE_PYTHON, (path.name, key, value)
        # Outside comments, a CPython 3.10 patch release is only ever one of
        # the two above, so no run script can pin a third.
        allowed = {REFERENCE_PYTHON, FINAL_BINARY_PYTHON}
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, 1):
            if line.lstrip().startswith("#"):
                continue
            for version in re.findall(r"\b3\.10\.\d+\b", line):
                assert version in allowed, f"{path.name}:{number}: {line.strip()}"


def test_the_advisory_scan_runs_off_path_and_audits_each_ci_interpreter() -> None:
    # pip-audit runs on the optional interpreter without putting it on
    # the job's PATH, and audits the slice of every lock each CI interpreter
    # installs.
    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert parsed["env"]["PIP_AUDIT_PYTHON"] == PYTHON_312
    assert parsed["env"]["PIP_AUDIT_VIEWS"].split() == [
        REFERENCE_PYTHON,
        PYTHON_312,
    ]
    steps = parsed["jobs"]["deny"]["steps"]
    [setup] = [s for s in steps if s.get("uses", "").startswith(SETUP_PYTHON)]
    assert setup["with"] == {
        "python-version": "${{ env.PIP_AUDIT_PYTHON }}",
        "update-environment": False,
    }
    [scan] = [s for s in steps if s.get("name") == "pip-audit (committed Python locks)"]
    assert (
        scan["env"]["AUDIT_PYTHON"]
        == f"${{{{ steps.{setup['id']}.outputs.python-path }}}}"
    )
    # Off PATH means no `LD_LIBRARY_PATH` from setup-python, and its shared
    # CPython cannot load `libpython` without one (Rust `40782653910`).
    assert (
        'export LD_LIBRARY_PATH="${AUDIT_PYTHON%/bin/*}/lib${LD_LIBRARY_PATH:+:'
        in scan["run"].splitlines()[1]
    )
    assert "for python in $PIP_AUDIT_VIEWS; do" in scan["run"]
    assert ".github/release/lock_view.py" in scan["run"]


def test_sanitizer_builds_the_reference_interpreter() -> None:
    parsed = yaml.safe_load(SANITIZER_WORKFLOW.read_text(encoding="utf-8"))
    assert parsed["env"]["PYTHON_VERSION"] == REFERENCE_PYTHON
    builder = SANITIZER_BUILDER.read_text(encoding="utf-8")
    pins = re.findall(r'^readonly PYTHON_VERSION="([^"]+)"$', builder, re.MULTILINE)
    assert pins == [REFERENCE_PYTHON]
    assert f"Build pinned CPython {REFERENCE_PYTHON} with AddressSanitizer" in builder


def docs_workflow() -> dict[str, Any]:
    return yaml.safe_load(DOCS_WORKFLOW.read_text(encoding="utf-8"))


def optional_python_job() -> dict[str, Any]:
    return docs_workflow()["jobs"][OPTIONAL_PYTHON_JOB]


def optional_python_test_step() -> dict[str, Any]:
    return step_with_run(optional_python_job(), "test_installed_wheel.py")


def artifact_step(job: dict[str, Any], action: str, name: str) -> dict[str, Any]:
    return unique_step(
        job["steps"],
        lambda step: step.get("uses", "").startswith(action)
        and step.get("with", {}).get("name") == name,
    )


def test_optional_python_job_is_non_blocking_and_uses_the_shared_host() -> None:
    parsed = docs_workflow()
    job = parsed["jobs"][OPTIONAL_PYTHON_JOB]
    assert parsed["env"]["OPTIONAL_PYTHON_VERSION"] == PYTHON_312
    assert job["continue-on-error"] is True
    assert job["needs"] == "build"
    assert job["runs-on"] == parsed["jobs"]["build"]["runs-on"] == "ubuntu-24.04"
    assert "strategy" not in job
    assert all(
        OPTIONAL_PYTHON_JOB
        not in (
            [other["needs"]]
            if isinstance(other.get("needs"), str)
            else other.get("needs", [])
        )
        for other in parsed["jobs"].values()
    )
    setup = [
        step["with"]["python-version"]
        for step in job["steps"]
        if step.get("uses", "").startswith(SETUP_PYTHON)
    ]
    assert setup == ["${{ env.OPTIONAL_PYTHON_VERSION }}"]


def test_optional_python_leg_verifies_and_runs_the_shared_wheel() -> None:
    job = optional_python_job()
    download = artifact_step(job, "actions/download-artifact@", "docs-wheel")
    assert download["with"]["path"] == "dist"
    installed = optional_python_test_step()
    script = installed["run"]
    for required in (
        'python -m venv "${leg_dir}/venv"',
        "--require-hashes",
        "--only-binary=:all:",
        "-r .github/release/python-docs-build-requirements.txt",
        "sha256sum --check",
        'test -n "$WHEEL_FILENAME"',
        'test "$(basename "dist/"*.whl)" = "$WHEEL_FILENAME"',
        "--no-deps",
        'PYTHONPATH="" ATUNE_TEST_PYTHON="${leg_python}" "${leg_python}" -m pytest',
        "crates/atune_py/tests/test_installed_wheel.py",
        "crates/atune_py/tests/test_canonical_analysis.py",
    ):
        assert required in script, required
    assert (
        installed["env"]["WHEEL_FILENAME"]
        == "${{ needs.build.outputs.wheel_filename }}"
    )
    assert installed["env"]["WHEEL_SHA256"] == "${{ needs.build.outputs.wheel_sha256 }}"


def test_optional_python_leg_rejects_wrong_interpreter_version_and_base() -> None:
    script = optional_python_test_step()["run"]
    probe = re.search(r"-c '([^']*OPTIONAL_PYTHON_VERSION[^']*)'", script)
    assert probe is not None
    current = ".".join(str(part) for part in sys.version_info[:3])
    other = REFERENCE_PYTHON if current == PYTHON_312 else PYTHON_312
    environment = dict(os.environ)
    environment.pop("LD_PRELOAD", None)
    accepted = run_interpreter_probe(
        probe.group(1), current, sys.base_prefix, environment
    )
    assert accepted.returncode == 0, accepted.stderr
    assert accepted.stdout.strip() == sys.version

    wrong_version = run_interpreter_probe(
        probe.group(1), other, sys.base_prefix, environment
    )
    assert wrong_version.returncode != 0
    assert "AssertionError" in wrong_version.stderr
    wrong_base = run_interpreter_probe(probe.group(1), current, "/", environment)
    assert wrong_base.returncode != 0
    assert "AssertionError" in wrong_base.stderr


def run_interpreter_probe(
    probe: str, version: str, python_location: str, environment: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", probe],
        env={
            **environment,
            "OPTIONAL_PYTHON_VERSION": version,
            "pythonLocation": python_location,
        },
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )


def test_docs_build_uploads_the_hashed_wheel_for_retry() -> None:
    build = docs_workflow()["jobs"]["build"]
    assert "wheel_filename" in build["outputs"]
    assert "wheel_sha256" in build["outputs"]
    upload = artifact_step(build, "actions/upload-artifact@", "docs-wheel")
    assert upload["with"]["path"] == "dist/*.whl"
    assert upload["with"]["retention-days"] == 1
    assert upload["with"]["compression-level"] == 0
    assert upload["with"]["overwrite"] is True


def test_docs_deploy_downloads_and_verifies_the_same_wheel() -> None:
    deploy = docs_workflow()["jobs"]["deploy"]
    assert deploy["runs-on"] == "ubuntu-24.04"
    download = artifact_step(deploy, "actions/download-artifact@", "docs-wheel")
    assert download["with"]["path"] == "dist"
    verify = unique_step(
        deploy["steps"],
        lambda step: "WHEEL_FILENAME" in step.get("env", {})
        and "sha256sum --check --strict" in step.get("run", ""),
    )
    assert (
        verify["env"]["WHEEL_FILENAME"] == "${{ needs.build.outputs.wheel_filename }}"
    )
    assert verify["env"]["WHEEL_SHA256"] == "${{ needs.build.outputs.wheel_sha256 }}"


COVERAGE_TOTAL = (
    "Filename  Regions  Missed Regions  Cover  Functions  Missed Functions  "
    "Executed  Lines  Missed Lines  Cover  Branches  Missed Branches  Cover\n"
    "-----\n"
    "TOTAL  200  20  90.00%  10  1  90.00%  100  5  95.00%  0  0  -\n"
)


def _coverage_job() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["coverage"]


def test_coverage_is_report_only_on_every_push() -> None:
    # No floor is imposed, so the job measures and reports
    # and can never fail the run.
    job = _coverage_job()
    assert "if" not in job or "head.repo.full_name" not in job["if"]
    assert job["continue-on-error"] is True
    [toolchain] = [
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("dtolnay/rust-toolchain@")
    ]
    assert toolchain["with"] == {
        "toolchain": "${{ env.GUI_RUST }}",
        "components": "llvm-tools-preview",
    }
    [install] = [
        step["run"]
        for step in job["steps"]
        if step.get("name") == "install cargo-llvm-cov"
    ]
    assert install == (
        "bash .github/release/install_pinned_tool.sh "
        '"$RUNNER_TEMP/atune-ci-tools" cargo-llvm-cov "$CARGO_LLVM_COV"'
    )
    [report] = [
        step
        for step in job["steps"]
        if step.get("name") == "workspace coverage (report only)"
    ]
    run = report["run"]
    assert (
        "cargo llvm-cov --locked --workspace --all-features --summary-only "
        "--no-fail-fast" in run
    )
    assert "fail-under" not in run


@pytest.mark.parametrize(
    ("replay", "status", "step_status"),
    [
        (COVERAGE_TOTAL, 0, 0),
        (COVERAGE_TOTAL, 101, 0),
        ("error: could not compile\n", 101, 1),
    ],
    ids=["passed", "failed-tests", "no-report"],
)
def test_the_coverage_step_reports_its_totals_and_fails_only_without_them(
    tmp_path: Path, replay: str, status: int, step_status: int
) -> None:
    # A failed test still yields totals, which are the job's whole point; no
    # totals means nothing was measured, and the step says so by failing the
    # job, which `continue-on-error` keeps out of the run's conclusion.
    [report] = [
        step
        for step in _coverage_job()["steps"]
        if step.get("name") == "workspace coverage (report only)"
    ]
    stub = tmp_path / "bin"
    stub.mkdir()
    (tmp_path / "replay.txt").write_text(replay, encoding="utf-8")
    cargo = stub / "cargo"
    cargo.write_text(
        f"#!/bin/sh\ncat '{tmp_path / 'replay.txt'}'\nexit {status}\n",
        encoding="utf-8",
    )
    cargo.chmod(0o755)
    summary = tmp_path / "summary.md"
    environment = {
        key: value for key, value in os.environ.items() if key != "LD_PRELOAD"
    }
    # GitHub's `shell: bash` is `bash --noprofile --norc -eo pipefail {0}`.
    completed = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", report["run"]],
        env={
            **environment,
            "PATH": f"{stub}:{environment['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(summary),
            "pythonLocation": str(tmp_path / "python"),
        },
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == step_status, completed.stderr
    text = summary.read_text(encoding="utf-8")
    assert f"`cargo llvm-cov` exit status: {status} " in text
    if replay == COVERAGE_TOTAL:
        assert "| Lines | 100 | 5 | 95.00% |" in text
        assert "| Regions | 200 | 20 | 90.00% |" in text
        assert "| Functions | 10 | 1 | 90.00% |" in text
    else:
        assert "No totals" in text and "| Lines |" not in text


def test_the_coverage_step_ignores_the_runners_cargo_configuration(
    tmp_path: Path,
) -> None:
    # Ignore inherited Cargo settings so the profile uses the declared toolchain.
    [report] = [
        step
        for step in _coverage_job()["steps"]
        if step.get("name") == "workspace coverage (report only)"
    ]
    stub = tmp_path / "bin"
    stub.mkdir()
    seen = tmp_path / "environment.txt"
    cargo = stub / "cargo"
    cargo.write_text(f"#!/bin/sh\nenv > '{seen}'\n", encoding="utf-8")
    cargo.chmod(0o755)
    environment = {
        key: value for key, value in os.environ.items() if key != "LD_PRELOAD"
    }
    completed = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", report["run"]],
        env={
            **environment,
            "PATH": f"{stub}:{environment['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "pythonLocation": "/runner/_work/_tool/Python/3.10.22/arm64",
            "LIBRARY_PATH": "/usr/local/lib",
            "RUSTFLAGS": "-Clink-arg=-fuse-ld=mold -Ctarget-cpu=native",
            "RUSTC_WRAPPER": "sccache",
            "CARGO_BUILD_RUSTC_WRAPPER": "sccache",
        },
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    # The stub reports no totals, so the step fails by design; the
    # environment it handed `cargo` is what this test reads.
    assert completed.returncode == 1, completed.stderr
    variables = dict(
        line.split("=", 1)
        for line in seen.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    # Set but empty: an empty `RUSTFLAGS` replaces every rustflags entry in
    # Cargo's configuration, and an empty wrapper replaces `rustc-wrapper`.
    assert variables.get("RUSTFLAGS") == ""
    assert variables.get("CARGO_BUILD_RUSTC_WRAPPER") == ""
    assert "RUSTC_WRAPPER" not in variables
    # PyO3 links `-lpython3.10` from the interpreter's build-time LIBDIR,
    # which a relocated toolcache does not have; the linker's search path
    # names setup-python's real copy first, and keeps the runner's own.
    assert variables.get("LIBRARY_PATH") == (
        "/runner/_work/_tool/Python/3.10.22/arm64/lib:/usr/local/lib"
    )


def test_docs_push_runs_never_share_a_concurrency_slot() -> None:
    # A workflow-level group holds one running and one pending run, so
    # with push runs grouped by branch a plan-only push displaced a code
    # commit's pending Docs run. Push runs never deploy, so keying them
    # by commit cannot race a deploy, which the job-level group serialises.
    parsed = yaml.safe_load(DOCS_WORKFLOW.read_text(encoding="utf-8"))
    group = parsed["concurrency"]["group"]
    assert "github.event_name == 'push' && github.sha" in group, group
    assert "github.event.pull_request.head.label" in group, group
    assert parsed["concurrency"]["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' }}"
    )
    deploy = parsed["jobs"]["deploy"]
    assert "push" not in deploy["if"], deploy["if"]
    assert deploy["concurrency"] == {
        "group": "${{ github.workflow }} deploy",
        "cancel-in-progress": False,
    }


def _docs_build_step(name: str) -> str:
    parsed = yaml.safe_load(DOCS_WORKFLOW.read_text(encoding="utf-8"))
    return next(
        step["run"]
        for step in parsed["jobs"]["build"]["steps"]
        if step.get("name") == name
    )


def test_installed_wheel_regressions_serve_a_study_with_the_built_cli() -> None:
    # ATUNE_TEST_CLI enables the installed-wheel remote storage test.
    script = _docs_build_step("installed-wheel Python regressions")
    for required in (
        "cargo build --locked -p atune_cli",
        "cargo metadata --locked --format-version 1 --no-deps",
        'test -x "$atune_cli"',
        'ATUNE_TEST_CLI="$atune_cli"',
    ):
        assert required in script, required
    assert "target/debug" not in script


def test_the_showcase_browser_harness_unit_tests_run() -> None:
    script = _docs_build_step("browser harness unit tests")
    assert (
        "python3 -m unittest crates/atune_showcase/scripts/test_browser_check.py"
        in script
    )
