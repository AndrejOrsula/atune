"""Regression tests for the Rust action's bounded rustup PATH bootstrap."""

from __future__ import annotations

import os
import re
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
    ROOT / ".github/workflows/bench.yml",
    ROOT / ".github/workflows/release-staging.yml",
    ROOT / ".github/workflows/wheels.yml",
)
HELPER = ROOT / ".github/release/bootstrap_rustup_path.sh"
RUSTUP_PINS = {
    arch: (url, digest)
    for arch, url, digest in re.findall(
        r"Linux-(x86_64|aarch64)\)\s+rustup_init_url=(\S+)"
        r"\s+rustup_init_sha256=([0-9a-f]{64})",
        HELPER.read_text(encoding="utf-8"),
    )
}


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
    runner_temp: Path | None = None,
    github_env: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GITHUB_PATH": str(github_path),
        "PATH": os.pathsep.join((str(entry) for entry in path_entries)),
    }
    for name, value in (("RUNNER_TEMP", runner_temp), ("GITHUB_ENV", github_env)):
        if value is None:
            env.pop(name, None)
        else:
            env[name] = str(value)
    env.pop("RUSTUP_HOME", None)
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


def _fake_rustup_installer(tmp_path: Path) -> Path:
    """Fake `curl`, `sha256sum` and `uname`, so the tests need no network.

    `curl` records the URL and saves, at its `--output` path, a rustup-init
    that records its arguments and creates the proxy where the real one
    would. `sha256sum` records the line it was asked to check and passes
    unless `$RUNNER_TEMP/sha256-mismatch` exists. `uname -m` prints
    `$RUNNER_TEMP/fake-machine` if present, else `x86_64`."""
    fake_bin = tmp_path / "fake bin"
    fake_bin.mkdir()
    _write_executable(
        fake_bin / "curl",
        "#!/usr/bin/env bash\n"
        'output=""\n'
        "while [[ $# -gt 1 ]]; do\n"
        '    if [[ "$1" == --output ]]; then output="$2"; shift; fi\n'
        "    shift\n"
        "done\n"
        'printf "%s\\n" "$1" > "$RUNNER_TEMP/curl-url"\n'
        "cat > \"$output\" <<'INSTALLER'\n"
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$@" > "$RUNNER_TEMP/installer-args"\n'
        'printf "%s\\n" "$CARGO_HOME" "$RUSTUP_HOME" > "$RUNNER_TEMP/installer-env"\n'
        'mkdir -p "$CARGO_HOME/bin"\n'
        'printf "#!/bin/sh\\n" > "$CARGO_HOME/bin/rustup"\n'
        'chmod +x "$CARGO_HOME/bin/rustup"\n'
        "INSTALLER\n",
    )
    _write_executable(
        fake_bin / "sha256sum",
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$@" > "$RUNNER_TEMP/sha256-args"\n'
        'cat > "$RUNNER_TEMP/sha256-check"\n'
        '[[ ! -e "$RUNNER_TEMP/sha256-mismatch" ]]\n',
    )
    _write_executable(
        fake_bin / "uname",
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        "    -s) echo Linux ;;\n"
        '    -m) cat "$RUNNER_TEMP/fake-machine" 2>/dev/null || echo x86_64 ;;\n'
        "esac\n",
    )
    return fake_bin


def _unusable_shared_proxy(tmp_path: Path) -> Path:
    cargo_home = tmp_path / "shared cargo home"
    (cargo_home / "bin").mkdir(parents=True)
    (cargo_home / "bin" / "rustup").write_text("not executable", encoding="utf-8")
    return cargo_home


def test_rustup_init_pins_cover_both_linux_runner_architectures() -> None:
    assert RUSTUP_PINS == {
        "x86_64": (
            "https://static.rust-lang.org/rustup/archive/1.29.3/"
            "x86_64-unknown-linux-gnu/rustup-init",
            "b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55",
        ),
        "aarch64": (
            "https://static.rust-lang.org/rustup/archive/1.29.3/"
            "aarch64-unknown-linux-gnu/rustup-init",
            "9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282",
        ),
    }
    assert "sh.rustup.rs" not in HELPER.read_text(encoding="utf-8")


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_unusable_cargo_proxy_on_a_runner_gets_a_job_local_rustup(
    tmp_path: Path,
    machine: str,
) -> None:
    cargo_home = tmp_path / "shared cargo home"
    candidate_bin = cargo_home / "bin"
    candidate_bin.mkdir(parents=True)
    candidate = candidate_bin / "rustup"
    candidate.write_text("not executable", encoding="utf-8")
    before = candidate.read_bytes()
    home = tmp_path / "runner home"
    home.mkdir()
    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    (runner_temp / "fake-machine").write_text(machine + "\n", encoding="utf-8")
    github_path = tmp_path / "github path"
    github_env = tmp_path / "github env"
    fake_bin = _fake_rustup_installer(tmp_path)

    result = _run_helper(
        path_entries=(fake_bin, Path("/usr/bin"), Path("/bin")),
        cargo_home=cargo_home,
        github_path=github_path,
        home=home,
        runner_temp=runner_temp,
        github_env=github_env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    local_cargo = runner_temp / "atune-cargo-home"
    local_rustup = runner_temp / "atune-rustup-home"
    assert "using a job-local rustup" in result.stdout
    assert github_env.read_text(encoding="utf-8") == (
        f"CARGO_HOME={local_cargo}\nRUSTUP_HOME={local_rustup}\n"
    )
    assert github_path.read_text(encoding="utf-8") == f"{local_cargo / 'bin'}\n"
    assert (local_cargo / "bin" / "rustup").is_file()
    args = (runner_temp / "installer-args").read_text(encoding="utf-8").split()
    assert args == ["--default-toolchain", "none", "--no-modify-path", "-y"]
    assert (runner_temp / "installer-env").read_text(encoding="utf-8") == (
        f"{local_cargo}\n{local_rustup}\n"
    )
    pinned_url, pinned_sha256 = RUSTUP_PINS[machine]
    assert (runner_temp / "curl-url").read_text(encoding="utf-8") == (f"{pinned_url}\n")
    downloaded = runner_temp / "atune-rustup-init" / "rustup-init"
    assert (runner_temp / "sha256-check").read_text(encoding="utf-8") == (
        f"{pinned_sha256}  {downloaded}\n"
    )
    assert (runner_temp / "sha256-args").read_text(encoding="utf-8").split() == [
        "--check",
        "--strict",
    ]
    assert not downloaded.parent.exists()
    assert candidate.read_bytes() == before
    assert sorted(path.name for path in home.iterdir()) == []


def test_a_digest_mismatch_runs_and_publishes_nothing(tmp_path: Path) -> None:
    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    (runner_temp / "sha256-mismatch").write_text("", encoding="utf-8")
    github_path = tmp_path / "github path"
    github_env = tmp_path / "github env"

    result = _run_helper(
        path_entries=(_fake_rustup_installer(tmp_path), Path("/usr/bin"), Path("/bin")),
        cargo_home=_unusable_shared_proxy(tmp_path),
        github_path=github_path,
        home=tmp_path,
        runner_temp=runner_temp,
        github_env=github_env,
    )

    assert result.returncode != 0
    assert (runner_temp / "curl-url").exists()
    assert not (runner_temp / "installer-args").exists()
    assert not (runner_temp / "atune-cargo-home" / "bin" / "rustup").exists()
    assert not github_path.exists()
    assert not github_env.exists()


def test_an_unsupported_runner_downloads_nothing(tmp_path: Path) -> None:
    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    (runner_temp / "fake-machine").write_text("riscv64\n", encoding="utf-8")
    github_path = tmp_path / "github path"

    result = _run_helper(
        path_entries=(_fake_rustup_installer(tmp_path), Path("/usr/bin"), Path("/bin")),
        cargo_home=_unusable_shared_proxy(tmp_path),
        github_path=github_path,
        home=tmp_path,
        runner_temp=runner_temp,
        github_env=tmp_path / "github env",
    )

    assert result.returncode != 0
    assert "no pinned rustup-init for Linux-riscv64" in result.stderr
    assert not (runner_temp / "curl-url").exists()
    assert not github_path.exists()


def test_job_local_rustup_starts_from_empty_homes(tmp_path: Path) -> None:
    # A self-hosted runner kept RUNNER_TEMP between jobs: a later job found a 1.92.0
    # toolchain without rustc, and rustup reported it "unchanged" instead of
    # reinstalling it.  Leftovers from an earlier job must not survive.
    cargo_home = tmp_path / "shared cargo home"
    (cargo_home / "bin").mkdir(parents=True)
    (cargo_home / "bin" / "rustup").write_text("not executable", encoding="utf-8")
    home = tmp_path / "runner home"
    home.mkdir()
    runner_temp = tmp_path / "runner temp"
    stale_toolchain = (
        runner_temp
        / "atune-rustup-home"
        / "toolchains"
        / "1.92.0-x86_64-unknown-linux-gnu"
    )
    (stale_toolchain / "lib").mkdir(parents=True)
    (stale_toolchain / "lib" / "librustc_driver.so").write_text("", encoding="utf-8")
    stale_cargo = runner_temp / "atune-cargo-home" / "bin" / "cargo"
    stale_cargo.parent.mkdir(parents=True)
    stale_cargo.write_text("", encoding="utf-8")
    fake_bin = _fake_rustup_installer(tmp_path)

    result = _run_helper(
        path_entries=(fake_bin, Path("/usr/bin"), Path("/bin")),
        cargo_home=cargo_home,
        github_path=tmp_path / "github path",
        home=home,
        runner_temp=runner_temp,
        github_env=tmp_path / "github env",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert not stale_toolchain.exists()
    assert not stale_cargo.exists()
    assert (runner_temp / "atune-rustup-home").is_dir()
    assert (runner_temp / "atune-cargo-home" / "bin" / "rustup").is_file()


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
