"""Tests for the CLI installers and the release workflow they read.

`install.sh` runs under `sh` against a fake release: stub `curl`, `uname` and
`sysctl` commands serve local archives and pretend to be other machines.
`install.ps1` runs under PowerShell 7 with a stub `Invoke-WebRequest`, and its
tests are skipped where `pwsh` is not installed. No test touches the network.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
INSTALLER = ROOT / "install.sh"
PS_INSTALLER = ROOT / "install.ps1"
WORKFLOW = ROOT / ".github/workflows/cli.yml"
VERSION = "0.2.0"

CURL = """#!/bin/sh
out= url=
while [ $# -gt 0 ]; do
  case $1 in
    -o) out=$2; shift 2 ;;
    --proto) shift 2 ;;
    -*) shift ;;
    *) url=$1; shift ;;
  esac
done
printf '%s\\n' "$url" >> "$FAKE_LOG"
file="$FAKE_RELEASE/${url##*/}"
[ -f "$file" ] || exit 22
cp "$file" "$out"
"""
UNAME = """#!/bin/sh
case $1 in -s) echo "$FAKE_OS" ;; -m) echo "$FAKE_ARCH" ;; esac
"""
SYSCTL = """#!/bin/sh
[ -n "${FAKE_ARM64:-}" ] && echo "$FAKE_ARM64"
"""


def _script(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _release(directory: Path, target: str, *, corrupt: bool = False) -> None:
    """Writes `atune-<target>.tar.gz` and its `.sha256` the way cli.yml does."""
    name = f"atune-{target}"
    staging = directory / "staging" / name
    staging.mkdir(parents=True)
    _script(staging / "atune", f'#!/bin/sh\necho "atune {VERSION}"\n')
    archive = directory / f"{name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging, arcname=name)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if corrupt:
        digest = "0" * 64
    (directory / f"{name}.tar.gz.sha256").write_text(
        f"{digest}  {name}.tar.gz\n", encoding="utf-8"
    )


class Machine:
    """A fake machine with a home directory, stub commands and a release."""

    def __init__(self, root: Path, os_name: str, arch: str, arm64: str = "") -> None:
        self.home = root / "home"
        self.home.mkdir()
        self.release = root / "release"
        self.release.mkdir()
        self.log = root / "downloads.log"
        stubs = root / "stubs"
        stubs.mkdir()
        _script(stubs / "curl", CURL)
        _script(stubs / "uname", UNAME)
        _script(stubs / "sysctl", SYSCTL)
        self.env = {
            "PATH": f"{stubs}:{os.environ['PATH']}",
            "HOME": str(self.home),
            "FAKE_OS": os_name,
            "FAKE_ARCH": arch,
            "FAKE_ARM64": arm64,
            "FAKE_RELEASE": str(self.release),
            "FAKE_LOG": str(self.log),
        }

    def install(self, **env: str) -> subprocess.CompletedProcess[str]:
        # `curl ... | sh` feeds the script on standard input.
        return subprocess.run(
            ["sh", "-s"],
            input=INSTALLER.read_text(encoding="utf-8"),
            env={**self.env, **env},
            capture_output=True,
            text=True,
            check=False,
        )

    def downloads(self) -> list[str]:
        if not self.log.exists():
            return []
        return self.log.read_text(encoding="utf-8").split()


def test_installs_the_latest_release_into_the_home_bin(tmp_path: Path) -> None:
    machine = Machine(tmp_path, "Linux", "x86_64")
    _release(machine.release, "x86_64-unknown-linux-musl")

    result = machine.install()

    assert result.returncode == 0, result.stderr
    binary = machine.home / ".local/bin/atune"
    assert (
        subprocess.run(
            [binary, "--version"], capture_output=True, text=True, check=True
        ).stdout
        == f"atune {VERSION}\n"
    )
    base = "https://github.com/AndrejOrsula/atune/releases/latest/download"
    assert machine.downloads() == [
        f"{base}/atune-x86_64-unknown-linux-musl.tar.gz",
        f"{base}/atune-x86_64-unknown-linux-musl.tar.gz.sha256",
    ]
    assert f"installed atune {VERSION} to {binary}" in result.stderr
    assert "add" in result.stderr and "to your PATH" in result.stderr
    assert sorted(p.name for p in binary.parent.iterdir()) == ["atune"]


@pytest.mark.parametrize("version", ["0.2.0", "v0.2.0"])
def test_a_pinned_version_downloads_that_release(tmp_path: Path, version: str) -> None:
    machine = Machine(tmp_path, "Linux", "aarch64")
    _release(machine.release, "aarch64-unknown-linux-musl")
    target_dir = tmp_path / "bin"

    result = machine.install(
        ATUNE_VERSION=version,
        ATUNE_INSTALL_DIR=str(target_dir),
        PATH=f"{target_dir}:{machine.env['PATH']}",
    )

    assert result.returncode == 0, result.stderr
    assert (target_dir / "atune").is_file()
    assert machine.downloads()[0] == (
        "https://github.com/AndrejOrsula/atune/releases/download/v0.2.0/"
        "atune-aarch64-unknown-linux-musl.tar.gz"
    )
    assert "to your PATH" not in result.stderr


@pytest.mark.parametrize(
    ("os_name", "arch", "arm64", "target"),
    [
        ("Linux", "amd64", "", "x86_64-unknown-linux-musl"),
        ("Linux", "arm64", "", "aarch64-unknown-linux-musl"),
        ("Darwin", "arm64", "1", "aarch64-apple-darwin"),
        ("Darwin", "x86_64", "", "x86_64-apple-darwin"),
        # An x86_64 shell under Rosetta on Apple silicon.
        ("Darwin", "x86_64", "1", "aarch64-apple-darwin"),
    ],
)
def test_each_machine_gets_its_native_archive(
    tmp_path: Path, os_name: str, arch: str, arm64: str, target: str
) -> None:
    machine = Machine(tmp_path, os_name, arch, arm64)
    _release(machine.release, target)

    result = machine.install()

    assert result.returncode == 0, result.stderr
    assert machine.downloads()[0].endswith(f"/atune-{target}.tar.gz")


def test_a_checksum_mismatch_installs_nothing(tmp_path: Path) -> None:
    machine = Machine(tmp_path, "Linux", "x86_64")
    _release(machine.release, "x86_64-unknown-linux-musl", corrupt=True)

    result = machine.install()

    assert result.returncode != 0
    assert "checksum mismatch" in result.stderr
    assert not (machine.home / ".local").exists()


def test_a_missing_release_fails_with_a_hint(tmp_path: Path) -> None:
    machine = Machine(tmp_path, "Linux", "x86_64")

    result = machine.install(ATUNE_VERSION="9.9.9")

    assert result.returncode != 0
    assert "download failed; check ATUNE_VERSION" in result.stderr
    assert not (machine.home / ".local").exists()


@pytest.mark.parametrize(
    ("os_name", "arch", "message"),
    [
        ("MINGW64_NT-10.0", "x86_64", "/latest/download/install.ps1 | iex"),
        ("FreeBSD", "amd64", "no prebuilt atune for FreeBSD"),
        ("Linux", "riscv64", "no prebuilt atune for riscv64"),
    ],
)
def test_an_unsupported_machine_downloads_nothing(
    tmp_path: Path, os_name: str, arch: str, message: str
) -> None:
    machine = Machine(tmp_path, os_name, arch)

    result = machine.install()

    assert result.returncode != 0
    assert message in result.stderr
    assert machine.downloads() == []


def _workflow() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_the_release_builds_every_archive_the_installer_asks_for() -> None:
    platforms = _workflow()["jobs"]["build"]["strategy"]["matrix"]["platform"]
    built = {platform["target"] for platform in platforms}
    installable = {
        f"{arch}-{os_name}"
        for arch, os_name in itertools.product(
            ("x86_64", "aarch64"), ("unknown-linux-musl", "apple-darwin")
        )
    }
    assert built == installable | {"x86_64-pc-windows-msvc"}


def test_the_release_attaches_the_installer() -> None:
    publish = _workflow()["jobs"]["publish"]
    assert publish["if"] == "github.event_name == 'release'"
    assert publish["permissions"] == {"contents": "write"}
    run = "\n".join(step.get("run", "") for step in publish["steps"])
    assert "cp install.sh install.ps1 dist/" in run
    assert 'gh release upload "$TAG" dist/*' in run


PWSH = shutil.which("pwsh")
needs_pwsh = pytest.mark.skipif(PWSH is None, reason="PowerShell 7 is not installed")
WINDOWS_ARCHIVE = "atune-x86_64-pc-windows-msvc"
INVOKE_WEB_REQUEST = """
function Invoke-WebRequest {
    param([Parameter(Position = 0)]$Uri, $OutFile, [switch]$UseBasicParsing)
    Add-Content -Path $env:FAKE_LOG -Value $Uri
    $source = Join-Path $env:FAKE_RELEASE ($Uri -split '/')[-1]
    if (-not (Test-Path $source)) { throw "404 $Uri" }
    Copy-Item $source $OutFile
}
"""


def _windows_release(directory: Path, *, corrupt: bool = False) -> None:
    """Writes the zip and `.sha256` the way cli.yml does on Windows."""
    archive = directory / f"{WINDOWS_ARCHIVE}.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        entry = zipfile.ZipInfo(f"{WINDOWS_ARCHIVE}/atune.exe")
        # A shell script stands in for atune.exe, so keep it executable.
        entry.create_system = 3
        entry.external_attr = 0o100755 << 16
        zip_file.writestr(entry, f'#!/bin/sh\necho "atune {VERSION}"\n')
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if corrupt:
        digest = "0" * 64
    # Git Bash's sha256sum marks binary mode with `*`.
    (directory / f"{archive.name}.sha256").write_text(
        f"{digest} *{archive.name}\n", encoding="utf-8"
    )


class WindowsMachine:
    """A home directory, a temporary directory and a fake release for pwsh."""

    def __init__(self, root: Path) -> None:
        self.home = root / "home"
        self.temp = root / "temp"
        self.release = root / "release"
        for directory in (self.home, self.temp, self.release):
            directory.mkdir()
        self.log = root / "downloads.log"
        self.env = {
            **os.environ,
            "HOME": str(self.home),
            "TMPDIR": str(self.temp),
            "FAKE_RELEASE": str(self.release),
            "FAKE_LOG": str(self.log),
        }
        for name in ("ATUNE_VERSION", "ATUNE_INSTALL_DIR"):
            self.env.pop(name, None)

    def install(self, **env: str) -> subprocess.CompletedProcess[str]:
        # `irm ... | iex` evaluates the script text.
        command = (
            INVOKE_WEB_REQUEST
            + f"Get-Content -Raw '{PS_INSTALLER}' | Invoke-Expression"
        )
        assert PWSH is not None
        return subprocess.run(
            [PWSH, "-NoProfile", "-NonInteractive", "-Command", command],
            env={**self.env, **env},
            capture_output=True,
            text=True,
            check=False,
        )

    def downloads(self) -> list[str]:
        if not self.log.exists():
            return []
        return self.log.read_text(encoding="utf-8").split()


@needs_pwsh
def test_powershell_installs_the_latest_release(tmp_path: Path) -> None:
    machine = WindowsMachine(tmp_path)
    _windows_release(machine.release)

    result = machine.install()

    assert result.returncode == 0, result.stderr
    target = machine.home / ".local" / "bin" / "atune.exe"
    assert f"installed atune {VERSION} to {target}" in result.stdout
    base = "https://github.com/AndrejOrsula/atune/releases/latest/download"
    assert machine.downloads() == [
        f"{base}/{WINDOWS_ARCHIVE}.zip",
        f"{base}/{WINDOWS_ARCHIVE}.zip.sha256",
    ]
    assert list(machine.temp.iterdir()) == []


@needs_pwsh
@pytest.mark.parametrize("version", ["0.2.0", "v0.2.0"])
def test_powershell_downloads_a_pinned_version(tmp_path: Path, version: str) -> None:
    machine = WindowsMachine(tmp_path)
    _windows_release(machine.release)
    target_dir = tmp_path / "bin"

    result = machine.install(ATUNE_VERSION=version, ATUNE_INSTALL_DIR=str(target_dir))

    assert result.returncode == 0, result.stderr
    assert (target_dir / "atune.exe").is_file()
    assert machine.downloads()[0] == (
        "https://github.com/AndrejOrsula/atune/releases/download/v0.2.0/"
        f"{WINDOWS_ARCHIVE}.zip"
    )


@needs_pwsh
def test_powershell_refuses_a_checksum_mismatch(tmp_path: Path) -> None:
    machine = WindowsMachine(tmp_path)
    _windows_release(machine.release, corrupt=True)

    result = machine.install()

    assert result.returncode != 0
    assert "checksum mismatch" in result.stderr + result.stdout
    assert not (machine.home / ".local" / "bin").exists()
    assert list(machine.temp.iterdir()) == []


@needs_pwsh
def test_powershell_reports_a_missing_release(tmp_path: Path) -> None:
    machine = WindowsMachine(tmp_path)

    result = machine.install(ATUNE_VERSION="9.9.9")

    assert result.returncode != 0
    assert "download failed; check ATUNE_VERSION" in result.stderr + result.stdout
    assert not (machine.home / ".local" / "bin").exists()
