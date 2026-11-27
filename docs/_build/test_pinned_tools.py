"""CI tools come from checksum-pinned upstream release archives, not `cargo install`.

`.github/release/install_pinned_tool.sh` owns one archive URL and SHA-256 per
tool, version and hosted Linux architecture (X64 or ARM64); the workflows name
only the tool and their version variable.
"""

from __future__ import annotations

import io
import os
import re
import stat
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
HELPER = ROOT / ".github/release/install_pinned_tool.sh"
TOOL_DIR = '"$RUNNER_TEMP/atune-ci-tools"'

# (workflow, job, step, tool, version variable)
INSTALL_STEPS = [
    (
        "rust.yml",
        "coverage",
        "install cargo-llvm-cov",
        "cargo-llvm-cov",
        "CARGO_LLVM_COV",
    ),
    ("rust.yml", "deny", "install the pinned cargo-deny", "cargo-deny", "CARGO_DENY"),
    (
        "rust.yml",
        "deny",
        "install the pinned cargo-audit",
        "cargo-audit",
        "CARGO_AUDIT",
    ),
    (
        "rust.yml",
        "deny",
        "install the pinned cargo-machete",
        "cargo-machete",
        "CARGO_MACHETE",
    ),
    ("docs.yml", "build", "install trunk", "trunk", "TRUNK_VERSION"),
    (
        "release-staging.yml",
        "assemble",
        "install pinned documentation bundler",
        "trunk",
        "TRUNK_VERSION",
    ),
]
TOOLS = ("cargo-llvm-cov", "cargo-deny", "cargo-audit", "cargo-machete", "trunk")
ROW = re.compile(
    r'^    "(?P<tool>[a-z-]+) (?P<version>[0-9.]+) (?P<arch>X64|ARM64)"\)\n'
    r"        url=(?P<url>\S+)\n"
    r"        sha256=(?P<sha256>\S+)\n"
    r"        member=(?P<member>\S+) ;;$",
    re.MULTILINE,
)
PINS = {
    (row["tool"], row["version"], row["arch"]): row.groupdict()
    for row in ROW.finditer(HELPER.read_text(encoding="utf-8"))
}


def workflow(name: str) -> dict[str, Any]:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def step(name: str, job: str, step_name: str) -> dict[str, Any]:
    [found] = [
        candidate
        for candidate in workflow(name)["jobs"][job]["steps"]
        if candidate.get("name") == step_name
    ]
    return found


@pytest.mark.parametrize(
    ("name", "job", "step_name", "tool", "variable"),
    INSTALL_STEPS,
    ids=[f"{row[0]}:{row[2]}" for row in INSTALL_STEPS],
)
def test_each_install_step_uses_the_pinned_helper(
    name: str, job: str, step_name: str, tool: str, variable: str
) -> None:
    run = step(name, job, step_name)["run"]
    assert run == (
        f'bash .github/release/install_pinned_tool.sh {TOOL_DIR} {tool} "${variable}"'
    )
    version = workflow(name)["env"][variable]
    for arch in ("X64", "ARM64"):
        assert (tool, version, arch) in PINS, (tool, version, arch)


def test_staging_deny_installs_the_pinned_binary_into_its_own_path() -> None:
    run = step(
        "release-staging.yml", "deny", "run fresh cargo-deny and record evidence"
    )["run"]
    install = (
        'bash .github/release/install_pinned_tool.sh "$tool_bin" cargo-deny "$CARGO_DENY"'
        ' 2>&1 | tee -a "$log"'
    )
    assert install in run
    assert 'tool_bin="$RUNNER_TEMP/atune-ci-tools"' in run
    assert run.index('export PATH="$tool_bin:$PATH"') < run.index(install)
    assert run.index(install) < run.index("cargo deny --locked check")
    for arch in ("X64", "ARM64"):
        assert (
            "cargo-deny",
            workflow("release-staging.yml")["env"]["CARGO_DENY"],
            arch,
        ) in PINS


def test_workflows_agree_on_shared_tool_versions() -> None:
    assert workflow("rust.yml")["env"]["CARGO_DENY"] == (
        workflow("release-staging.yml")["env"]["CARGO_DENY"]
    )
    assert workflow("docs.yml")["env"]["TRUNK_VERSION"] == (
        workflow("release-staging.yml")["env"]["TRUNK_VERSION"]
    )


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_no_workflow_builds_a_pinned_tool_from_source(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for tool in TOOLS:
        assert not re.search(rf"cargo install\b[^\n]*\b{re.escape(tool)}\b", text), tool


def test_every_pin_is_an_upstream_release_archive_and_digest() -> None:
    repositories = {
        "cargo-llvm-cov": "taiki-e/cargo-llvm-cov",
        "cargo-deny": "EmbarkStudios/cargo-deny",
        "cargo-audit": "rustsec/rustsec",
        "cargo-machete": "bnjbvr/cargo-machete",
        "trunk": "trunk-rs/trunk",
    }
    triples = {"X64": "x86_64-unknown-linux-", "ARM64": "aarch64-unknown-linux-"}
    assert {tool for tool, _, _ in PINS} == set(TOOLS)
    assert len(PINS) == 2 * len(TOOLS)
    for (tool, version, arch), pin in PINS.items():
        assert pin["url"].startswith(
            f"https://github.com/{repositories[tool]}/releases/download/"
        ), pin["url"]
        assert version in pin["url"] and triples[arch] in pin["url"], pin["url"]
        assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]), pin["sha256"]
        assert pin["member"].rsplit("/", 1)[-1] == tool


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _archive(path: Path, member: str, version_output: str) -> None:
    body = f"#!/bin/sh\nprintf '%s\\n' '{version_output}'\n".encode()
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(member)
        info.size = len(body)
        info.mode = 0o755
        archive.addfile(info, io.BytesIO(body))


def _run(
    tmp_path: Path,
    tool: str,
    version: str,
    arch: str,
    *,
    version_output: str,
    digest_matches: bool = True,
    bin_dir: Path | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path, Path, Path]:
    """Run the helper with fake `curl` and `sha256sum`, so no network is used.

    `curl` records its URL and copies the crafted archive to `--output`;
    `sha256sum` records the line it was asked to check and passes or fails
    as `digest_matches` says. `tar`, `mktemp` and `mv` are the real ones."""
    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    fake_bin = tmp_path / "fake bin"
    fake_bin.mkdir()
    records = tmp_path / "records"
    records.mkdir()
    archive = tmp_path / "upstream.tar.gz"
    pin = PINS.get((tool, version, arch))
    _archive(archive, pin["member"] if pin else tool, version_output)
    _write_executable(
        fake_bin / "curl",
        "#!/usr/bin/env bash\n"
        'output=""\n'
        "while [[ $# -gt 1 ]]; do\n"
        '    if [[ "$1" == --output ]]; then output="$2"; shift; fi\n'
        "    shift\n"
        "done\n"
        f'printf "%s\\n" "$1" > "{records}/curl-url"\n'
        f'cp "{archive}" "$output"\n',
    )
    _write_executable(
        fake_bin / "sha256sum",
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$@" > "{records}/sha256-args"\n'
        f'cat > "{records}/sha256-check"\n'
        f"exit {0 if digest_matches else 1}\n",
    )
    github_path = tmp_path / "github path"
    target = bin_dir if bin_dir is not None else runner_temp / "atune-ci-tools"
    env = {key: value for key, value in os.environ.items() if key != "LD_PRELOAD"}
    env.update(
        PATH=f"{fake_bin}:/usr/bin:/bin",
        RUNNER_TEMP=str(runner_temp),
        RUNNER_ARCH=arch,
        GITHUB_PATH=str(github_path),
    )
    result = subprocess.run(
        ["/bin/bash", str(HELPER), str(target), tool, version],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return result, target, github_path, records


@pytest.mark.parametrize(
    ("tool", "version", "arch", "version_output"),
    [
        ("cargo-deny", "0.22.1", "X64", "cargo-deny 0.22.1"),
        ("cargo-audit", "0.23.0", "ARM64", "cargo-audit 0.23.0"),
        ("cargo-machete", "0.10.1", "ARM64", "0.10.1"),
        ("cargo-llvm-cov", "0.9.2", "X64", "cargo-llvm-cov 0.9.2"),
        ("trunk", "0.22.2", "ARM64", "trunk 0.22.2"),
    ],
)
def test_a_verified_archive_installs_only_its_binary_on_github_path(
    tmp_path: Path, tool: str, version: str, arch: str, version_output: str
) -> None:
    result, target, github_path, records = _run(
        tmp_path, tool, version, arch, version_output=version_output
    )
    assert result.returncode == 0, result.stdout + result.stderr
    pin = PINS[(tool, version, arch)]
    assert (records / "curl-url").read_text(encoding="utf-8") == pin["url"] + "\n"
    check = (records / "sha256-check").read_text(encoding="utf-8")
    assert check.startswith(pin["sha256"] + "  ")
    assert (records / "sha256-args").read_text(
        encoding="utf-8"
    ) == "--check\n--strict\n"
    assert sorted(path.name for path in target.iterdir()) == [tool]
    assert os.access(target / tool, os.X_OK)
    assert github_path.read_text(encoding="utf-8") == f"{target}\n"
    assert f"installed {tool} {version} ({arch}) from {pin['url']}" in result.stdout
    # The download directory is gone; only the bin directory remains.
    assert sorted(path.name for path in target.parent.iterdir()) == [target.name]


def test_a_digest_mismatch_installs_nothing(tmp_path: Path) -> None:
    result, target, github_path, _ = _run(
        tmp_path,
        "cargo-deny",
        "0.22.1",
        "ARM64",
        version_output="cargo-deny 0.22.1",
        digest_matches=False,
    )
    assert result.returncode != 0
    assert not target.exists()
    assert not github_path.exists()
    assert list((tmp_path / "runner temp").iterdir()) == []


def test_a_binary_reporting_another_version_is_refused(tmp_path: Path) -> None:
    result, target, github_path, _ = _run(
        tmp_path, "trunk", "0.22.2", "X64", version_output="trunk 0.22.1"
    )
    assert result.returncode != 0
    assert "expected 'trunk 0.22.2'" in result.stderr
    assert not target.exists()
    assert not github_path.exists()


@pytest.mark.parametrize(
    ("version", "arch"), [("0.20.1", "X64"), ("0.20.2", "ARM"), ("0.20.2", "X86")]
)
def test_an_unpinned_version_or_architecture_downloads_nothing(
    tmp_path: Path, version: str, arch: str
) -> None:
    result, target, github_path, records = _run(
        tmp_path, "cargo-deny", version, arch, version_output=f"cargo-deny {version}"
    )
    assert result.returncode == 1
    assert "no pinned archive" in result.stderr
    assert not (records / "curl-url").exists()
    assert not target.exists()
    assert not github_path.exists()


def test_the_bin_directory_must_be_job_owned(tmp_path: Path) -> None:
    outside = tmp_path / "home" / ".cargo" / "bin"
    result, _, github_path, records = _run(
        tmp_path,
        "cargo-deny",
        "0.20.2",
        "X64",
        version_output="cargo-deny 0.20.2",
        bin_dir=outside,
    )
    assert result.returncode == 2
    assert "must be under RUNNER_TEMP" in result.stderr
    assert not (records / "curl-url").exists()
    assert not outside.exists()
    assert not github_path.exists()
