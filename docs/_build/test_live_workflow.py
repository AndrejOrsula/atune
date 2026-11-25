"""Static contracts for live, artifact, and supply-chain workflows."""

from __future__ import annotations

import ast
import copy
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
SAME_REPOSITORY_PR = (
    "github.event_name != 'pull_request' || "
    "github.event.pull_request.head.repo.full_name == github.repository"
)
DISPATCH_ONLY_LIVE = "github.event_name == 'workflow_dispatch' && inputs.live_tier"
RELEASE_OR_DEFAULT_DISPATCH = (
    "github.event_name == 'release' || (github.event_name == 'workflow_dispatch' "
    "&& inputs.deploy && github.ref == format('refs/heads/{0}', "
    "github.event.repository.default_branch))"
)

# The reference interpreter for CI is the final CPython 3.10 release.
REFERENCE_PYTHON = "3.10.22"
# setup-python's last CPython 3.10 asset for macOS arm64 and for Windows.
FINAL_BINARY_PYTHON = "3.10.11"
# The optional docs leg and required X64 training gate share this
# newer CPython; rust.yml also uses it for the advisory-scan helper.
PYTHON_312 = "3.12.16"
OPTIONAL_PYTHON_JOB = "python-3-12"
SETUP_PYTHON = "actions/setup-python@"

EXPECTED_WHEEL_PLATFORMS: list[tuple[Any, ...]] = [
    (
        ["self-hosted", "Linux", "X64", "docker-build"],
        "linux",
        "x86_64",
        "x86_64-unknown-linux-gnu",
        "2_17",
        REFERENCE_PYTHON,
    ),
    (
        ["self-hosted", "Linux", "ARM64", "docker-build"],
        "linux",
        "aarch64",
        "aarch64-unknown-linux-gnu",
        "2_17",
        REFERENCE_PYTHON,
    ),
    (
        ["self-hosted", "macOS", "X64"],
        "macos",
        "x86_64",
        "x86_64-apple-darwin",
        "",
        REFERENCE_PYTHON,
    ),
    (
        ["self-hosted", "macOS", "ARM64"],
        "macos",
        "aarch64",
        "aarch64-apple-darwin",
        "",
        FINAL_BINARY_PYTHON,
    ),
    (
        ["self-hosted", "Windows", "X64"],
        "windows",
        "x64",
        "x86_64-pc-windows-msvc",
        "",
        FINAL_BINARY_PYTHON,
    ),
]
EXPECTED_STAGING_PREFLIGHT: list[tuple[Any, str, str]] = [
    (["self-hosted", "Linux", "X64"], "linux-x86_64", "1.92.0"),
    (["self-hosted", "Linux", "X64"], "linux-x86_64", "1.100.0"),
    (["self-hosted", "Linux", "ARM64"], "linux-aarch64", "1.92.0"),
    (["self-hosted", "Linux", "ARM64"], "linux-aarch64", "1.100.0"),
    (["self-hosted", "macOS", "X64"], "macos-x86_64", "1.92.0"),
    (["self-hosted", "macOS", "X64"], "macos-x86_64", "1.100.0"),
    (["self-hosted", "macOS", "ARM64"], "macos-aarch64", "1.92.0"),
    (["self-hosted", "macOS", "ARM64"], "macos-aarch64", "1.100.0"),
    (["self-hosted", "Windows", "X64"], "windows-x86_64", "1.92.0"),
    (["self-hosted", "Windows", "X64"], "windows-x86_64", "1.100.0"),
]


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


def named_step(name: str) -> dict[str, Any]:
    """Return one uniquely named live-workflow step."""

    matches = [step for step in live_job()["steps"] if step.get("name") == name]
    assert len(matches) == 1
    return matches[0]


def release_portable_step(name: str) -> dict[str, Any]:
    """Return one uniquely named portable release-gate step."""

    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    matches = [
        step
        for step in parsed["jobs"]["release_portable"]["steps"]
        if step.get("name") == name
    ]
    assert len(matches) == 1
    return matches[0]


def test_runner_disk_reclaim_is_github_hosted_only() -> None:
    reclaim = release_portable_step("Reclaim runner disk")
    assert reclaim["if"] == "runner.environment == 'github-hosted'"
    assert "sudo rm -rf" in reclaim["run"]


def test_cli_example_preflight_uses_the_real_script_and_fails_closed(
    tmp_path: Path,
) -> None:
    parsed = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = parsed["jobs"]["release_portable"]["steps"]
    preflight = release_portable_step("CLI example runtime preflight")
    assert preflight["timeout-minutes"] == 1
    script = preflight["run"]
    for required in (
        "test -x /bin/sh",
        "command -v awk",
        "awk 'BEGIN {",
        "./examples/cli/tune_a_script.in/thermostat.sh --kp=0.18 --ki=0.0064 2>&1",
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
            release_portable_step("CLI example runtime preflight")["run"],
        ]
    else:
        command = [
            str(ROOT / "examples/cli/tune_a_script.in/thermostat.sh"),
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
    script = named_step("live tier — the real shared filesystem")["run"]
    assert "set -o pipefail" in script
    assert "cargo test --locked" in script
    assert "2>&1 | tee" in script
    assert "status=$?" in script
    assert 'exit "${status}"' in script
    assert "exit_code=%s" in script


def test_nfs_live_preflight_and_artifact_cover_the_filesystem_identity() -> None:
    preflight = named_step("refuse to pretend — the NFS prerequisite must be real")
    script = preflight["run"]
    for required in (
        "/proc/self/mountinfo",
        "nfs|nfs4",
        "ATUNE_NFS_DIR",
        'findmnt --raw --target "${nfs_dir}"',
    ):
        assert required in script

    retained = named_step("retain the NFS live evidence")["run"]
    assert "retain_outputs.sh --allow-missing" in retained
    assert "live-environment.txt" in retained
    assert "live-nfs.log" in retained


def test_every_workflow_tee_pipeline_enables_pipefail() -> None:
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in parsed.get("jobs", {}).items():
            for step in job.get("steps", []):
                script = step.get("run", "")
                for pipeline in re.finditer(r"\|\s*tee\b", script):
                    prefix = script[: pipeline.start()]
                    assert re.search(
                        r"(?m)^\s*set\s+(?:[-+][^\s]+\s+)*pipefail\b", prefix
                    ), f"{path}:{job_name}:{step.get('name')} lacks active pipefail"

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


def test_every_workflow_runner_selector_requires_self_hosted() -> None:
    for path in WORKFLOW_FILES:
        assert "pull_request_target" not in path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in parsed["jobs"].items():
            selector = job["runs-on"]
            if selector == "${{ matrix.platform.runner }}":
                runners = job["strategy"]["matrix"]["platform"]
            elif selector == "${{ matrix.runner }}":
                runners = job["strategy"]["matrix"]["include"]
            else:
                runners = None
            if runners is not None:
                assert runners
                for platform in runners:
                    assert isinstance(
                        platform["runner"], list
                    ), f"{path}:{job_name}:{platform} has a scalar matrix runner"
                    assert (
                        "self-hosted" in platform["runner"]
                    ), f"{path}:{job_name}:{platform} can select a hosted runner"
            else:
                assert isinstance(selector, list), (
                    f"{path}:{job_name} has a non-explicit runner selector: "
                    f"{selector!r}"
                )
                assert (
                    "self-hosted" in selector
                ), f"{path}:{job_name} does not require self-hosted: {selector!r}"
    live_selector = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "live"
    ]["runs-on"]
    assert "self-hosted" in live_selector
    assert "${{ inputs.live_runner }}" in live_selector


def test_linux_wheel_builders_require_docker() -> None:
    for path, job in (
        (RELEASE_WORKFLOW, "wheel_stage"),
        (WHEEL_WORKFLOW, "abi3-wheels"),
    ):
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        platforms = parsed["jobs"][job]["strategy"]["matrix"]["platform"]
        assert platforms
        for platform in platforms:
            assert isinstance(platform["runner"], list)
            if platform["os"] == "linux":
                assert "docker-build" in platform["runner"]
            else:
                assert "docker-build" not in platform["runner"]
        steps = parsed["jobs"][job]["steps"]
        docker_step = next(
            step
            for step in steps
            if step.get("name") == "verify Docker for Linux manylinux builds"
        )
        assert docker_step["if"] == "matrix.platform.os == 'linux'"
        script = docker_step["run"]
        assert "timeout" in script
        assert "docker info" in script

def test_pull_request_jobs_require_same_repository_heads() -> None:
    allowed_guards = {
        SAME_REPOSITORY_PR,
        "github.event_name != 'pull_request'",
        DISPATCH_ONLY_LIVE,
        RELEASE_OR_DEFAULT_DISPATCH,
    }
    for path in WORKFLOW_FILES:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        triggers = parsed.get("on", parsed.get(True, {}))
        if not isinstance(triggers, dict) or "pull_request" not in triggers:
            continue
        for job_name, job in parsed["jobs"].items():
            condition = " ".join(str(job.get("if", "")).split())
            assert condition in allowed_guards, (
                f"{path}:{job_name} has an unsafe or unbounded PR guard: "
                f"{condition!r}"
            )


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
    assert "retain_outputs.sh gitleaks-evidence" in retained["run"]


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
    assert assemble["env"]["ATUNE_STAGE"] == (
        "${{ github.workspace }}/../atune-release-staging"
    )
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
    """The 3.10 docs leg runs ordinary examples; required X64 gate owns training."""
    parsed = yaml.safe_load(DOCS_WORKFLOW.read_text())
    steps = parsed["jobs"]["build"]["steps"]
    install = next(
        step
        for step in steps
        if step.get("name") == "install optional Python example dependencies"
    )
    gate = next(
        step
        for step in steps
        if step.get("name") == "gate 11 — every Python example runs"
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
    # setup-python's install prefix, where both steps find the interpreter
    # the test interpreter's base install stands in for it.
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


def test_optional_python_leg_is_non_blocking_and_runs_installed_wheel_suites() -> None:
    parsed = yaml.safe_load(DOCS_WORKFLOW.read_text(encoding="utf-8"))
    assert parsed["env"]["OPTIONAL_PYTHON_VERSION"] == PYTHON_312
    job = parsed["jobs"][OPTIONAL_PYTHON_JOB]
    # Optional: the job can fail without failing the run.
    assert job["continue-on-error"] is True
    assert "strategy" not in job
    for name, other in parsed["jobs"].items():
        needs = other.get("needs", [])
        needs = [needs] if isinstance(needs, str) else needs
        assert OPTIONAL_PYTHON_JOB not in needs, name
    setup = [
        step["with"]["python-version"]
        for step in job["steps"]
        if step.get("uses", "").startswith(SETUP_PYTHON)
    ]
    assert setup == ["${{ env.OPTIONAL_PYTHON_VERSION }}"]
    script = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "installed-wheel Python regressions on CPython 3.12"
    )
    for required in (
        'python -m venv "${leg_dir}/venv"',
        "--require-hashes",
        "--only-binary=:all:",
        "-r .github/release/python-docs-build-requirements.txt",
        "maturin build --release --locked -m crates/atune_py/Cargo.toml",
        'test "${#wheels[@]}" -eq 1',
        '--no-deps "${wheels[0]}"',
        'PYTHONPATH="" ATUNE_TEST_PYTHON="${leg_python}" "${leg_python}" -m pytest',
        "crates/atune_py/tests/test_installed_wheel.py",
        "crates/atune_py/tests/test_canonical_analysis.py",
    ):
        assert required in script, required

    # The leg refuses any interpreter but the declared one.
    probe = re.search(r"-c '([^']*OPTIONAL_PYTHON_VERSION[^']*)'", script)
    assert probe is not None
    current = ".".join(str(part) for part in sys.version_info[:3])
    other = REFERENCE_PYTHON if current == PYTHON_312 else PYTHON_312
    environment = dict(os.environ)
    environment.pop("LD_PRELOAD", None)
    accepted = subprocess.run(
        [sys.executable, "-c", probe.group(1)],
        env={**environment, "OPTIONAL_PYTHON_VERSION": current},
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert accepted.returncode == 0, accepted.stderr
    assert accepted.stdout.strip() == sys.version
    refused = subprocess.run(
        [sys.executable, "-c", probe.group(1)],
        env={**environment, "OPTIONAL_PYTHON_VERSION": other},
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert refused.returncode != 0
    assert "AssertionError" in refused.stderr


COVERAGE_TOTAL = (
    "Filename  Regions  Missed Regions  Cover  Functions  Missed Functions  "
    "Executed  Lines  Missed Lines  Cover  Branches  Missed Branches  Cover\n"
    "-----\n"
    "TOTAL  200  20  90.00%  10  1  90.00%  100  5  95.00%  0  0  -\n"
)


def _coverage_job() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["coverage"]


def test_coverage_is_report_only_on_every_push() -> None:
    # Coverage has no minimum threshold: the job measures and reports
    # and can never fail the run.
    job = _coverage_job()
    assert job["if"] == SAME_REPOSITORY_PR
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
    # A self-hosted runner that shares an account's Cargo home hands
    # `cargo llvm-cov` that account's rustflags and compiler wrapper, and
    # binaries linked by mold write no profile data, so coverage read near
    # zero. The step runs in the contributing guide's command environment.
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
    # pyo3 links `-lpython3.10` from the interpreter's build-time LIBDIR,
    # which a relocated toolcache does not have; the linker's search path
    # names setup-python's real copy first, and keeps the runner's own.
    assert variables.get("LIBRARY_PATH") == (
        "/runner/_work/_tool/Python/3.10.22/arm64/lib:/usr/local/lib"
    )


def test_docs_push_runs_never_share_a_concurrency_slot() -> None:
    # a workflow-level group holds one running and one pending run, so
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
    # Without `ATUNE_TEST_CLI` the `atune serve` regression skips, so CI would
    # never exercise Python on `atune://` storage.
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
