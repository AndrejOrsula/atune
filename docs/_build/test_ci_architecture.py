"""Release coverage survives moving portable work to ARM64 runners."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / ".github/workflows/rust.yml"
DOCS = ROOT / ".github/workflows/docs.yml"


def jobs(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]


def step(job: dict, name: str) -> dict:
    matches = [entry for entry in job["steps"] if entry.get("name") == name]
    assert len(matches) == 1
    return matches[0]


def test_release_jobs_are_parallel_and_keep_the_existing_x64_check() -> None:
    release = jobs(RUST)
    x64, portable = release["release_gate"], release["release_portable"]
    assert x64["runs-on"] == ["self-hosted", "Linux", "X64"]
    assert portable["runs-on"] == ["self-hosted", "Linux"]
    assert "needs" not in x64 and "needs" not in portable
    assert x64["if"] == portable["if"]
    assert x64["timeout-minutes"] == 45
    assert portable["timeout-minutes"] == 90
    assert x64["env"]["CARGO_TARGET_DIR"] != portable["env"]["CARGO_TARGET_DIR"]
    assert [entry["name"] for entry in x64["steps"] if "run" in entry] == [
        "bootstrap rustup PATH",
        "enforce the selected Rust toolchain",
        "Python deps for the embedded atune_py gate",
        "locate the shared Python library",
        "Linux x86_64 pinned sampler tests",
        "gate 13 — parity, Rust arms against their goldens",
    ]
    assert step(x64, "gate 13 — parity, Rust arms against their goldens")["run"] == (
        "cargo dev check-parity --rust-golden"
    )
    # Every original non-setup command remains a portable gate.
    expected = {
        "Reclaim runner disk",
        "CLI example runtime preflight",
        "cargo fmt",
        "cargo clippy",
        "cargo test",
        "Optuna 5 interop round trips",
        "Optuna adapter, facade and CPU training callbacks",
        "cargo test --doc",
        "cargo test -p atune_core --features conformance --doc",
        "cargo test -p atune_core --no-default-features",
        "cargo test -p atune_core --doc --no-default-features",
        "cargo clippy -p atune_core --no-default-features",
        "cargo check -p atune --no-default-features",
        "gate 9 — generated pages are current",
        "gate 10 — every Rust example runs",
        "every guide link resolves",
        "mirrored lints — atune_py still enforces the workspace table",
        "cargo doc",
        "cargo doc --all-features",
        "cargo package --list — the published crates still package",
        "git diff whitespace check",
    }
    for feature in (
        "cmaes",
        "sqlite",
        "remote",
        "gp",
        "pb2",
        "carbs",
        "importance",
        "optuna-compat",
        "optuna-rdb",
        "diagnose",
    ):
        name = f"cargo test -p atune --features {feature}"
        expected.add(name)
        assert step(portable, name)["run"] == (
            f"cargo test --locked -p atune --features {feature} --all-targets"
        )
        if feature in ("cmaes", "sqlite", "remote", "diagnose"):
            expected.add(name + " --doc")
    for crate in ("atune_core", "atune"):
        for platform in ("Windows", "macOS ARM64"):
            expected.add(f"cargo clippy {crate} on {platform}")
    actual = {entry.get("name") for entry in portable["steps"] if "run" in entry}
    assert actual == expected | {
        "bootstrap rustup PATH",
        "enforce the selected Rust toolchain",
        "Python deps for the embedded atune_py gate",
        "locate the shared Python library",
    }
    assert "--rust-golden" not in str(portable)
    cross_toolchain = next(
        entry
        for entry in portable["steps"]
        if entry.get("uses", "").startswith("dtolnay/rust-toolchain@")
    )
    assert cross_toolchain["with"]["targets"] == (
        "x86_64-pc-windows-msvc, aarch64-apple-darwin"
    )


def test_all_cfg_gated_bit_pins_have_explicit_x64_filters() -> None:
    script = step(jobs(RUST)["release_gate"], "Linux x86_64 pinned sampler tests")[
        "run"
    ]
    gated_test = re.compile(
        r'#\[cfg\(all\(target_os = "linux", target_arch = "x86_64"\)\)\]'
        r"\s*#\[test\]\s*fn (\w+)"
    )
    names = []
    for path in (
        "crates/atune_core/src/sampler/tpe/tests.rs",
        "crates/atune/src/gp/mle.rs",
    ):
        names.extend(gated_test.findall((ROOT / path).read_text(encoding="utf-8")))
    assert len(names) == 6
    for name in names:
        assert name in script
    # CMA-ES guards an assertion within a test that exists on both CPUs.
    assert (
        "cmaes::optin_tests::the_default_is_optuna_initialization_bit_for_bit" in script
    )
    assert (
        'pinned_test atune_core "sampler::tpe::model::tests::$name" --no-default-features'
        in script
    )


@pytest.mark.parametrize(
    "summary,status",
    [("1 passed; 0 failed", 0), ("0 passed; 0 failed", 0), ("1 passed; 0 failed", 101)],
)
def test_pin_filters_require_a_real_successful_test(
    tmp_path: Path,
    summary: str,
    status: int,
) -> None:
    script = step(jobs(RUST)["release_gate"], "Linux x86_64 pinned sampler tests")[
        "run"
    ]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    cargo = fake_bin / "cargo"
    cargo.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CALLS'], 'a') as calls:\n"
        "    calls.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"print('test result: ok. {summary}; 0 ignored; 10 filtered out; finished in 0.0s')\n"
        f"sys.exit({status})\n",
        encoding="utf-8",
    )
    cargo.chmod(0o755)
    uname = fake_bin / "uname"
    uname.write_text(
        '#!/bin/sh\ncase "$1" in -s) echo Linux;; -m) echo x86_64;; esac\n',
        encoding="utf-8",
    )
    uname.chmod(0o755)
    calls = tmp_path / "calls"
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.defpath}",
            "RUNNER_TEMP": str(tmp_path),
            "CALLS": str(calls),
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if summary == "1 passed; 0 failed" and status == 0:
        assert result.returncode == 0, result.stdout + result.stderr
        invocations = [json.loads(line) for line in calls.read_text().splitlines()]
        assert len(invocations) == 12
        assert sum("--no-default-features" in args for args in invocations) == 5
        assert all(args[-3:] == ["--exact", "--color", "never"] for args in invocations)
        assert len({args[args.index("--lib") + 1] for args in invocations}) == 7
    else:
        assert result.returncode != 0
        assert len(calls.read_text().splitlines()) == 1
    assert not list(tmp_path.glob("atune-x64-pins.*"))


@pytest.mark.parametrize("arch", ["X64", "ARM64", "riscv64"])
def test_docs_deploy_matches_the_native_build_wheel(tmp_path: Path, arch: str) -> None:
    docs = jobs(DOCS)
    build, deploy = docs["build"], docs["deploy"]
    assert build["runs-on"] == ["self-hosted", "Linux"]
    assert build["outputs"]["runner_arch"] == "${{ steps.build_arch.outputs.arch }}"
    assert deploy["runs-on"] == [
        "self-hosted",
        "Linux",
        "${{ needs.build.outputs.runner_arch }}",
    ]
    configure = step(build, "configure the portable build")
    assert configure["id"] == "build_arch"
    assert configure["env"]["BUILD_ARCH"] == "${{ runner.arch }}"
    python = tmp_path / "python"
    (python / "lib").mkdir(parents=True)
    (python / "lib/libpython3.10.so").write_bytes(b"shared library fixture")
    output, environment = tmp_path / "output", tmp_path / "environment"
    result = subprocess.run(
        ["bash", "-c", configure["run"]],
        env={
            **os.environ,
            "BUILD_ARCH": arch,
            "pythonLocation": str(python),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_ENV": str(environment),
            "LIBRARY_PATH": "/existing/lib",
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if arch in ("X64", "ARM64"):
        assert result.returncode == 0, result.stderr
        assert output.read_text() == f"arch={arch}\n"
        assert environment.read_text() == f"LIBRARY_PATH={python}/lib:/existing/lib\n"
    else:
        assert result.returncode != 0
        assert not output.exists() and not environment.exists()


def test_build_jobs_isolate_outputs_and_ignore_runner_wrappers() -> None:
    for job in (
        jobs(RUST)["release_gate"],
        jobs(RUST)["release_portable"],
        jobs(DOCS)["build"],
    ):
        env = job["env"]
        assert env["CARGO_BUILD_JOBS"] == env["RUST_TEST_THREADS"] == "8"
        for name in (
            "RUSTFLAGS",
            "CARGO_BUILD_RUSTC_WRAPPER",
            "RUSTC_WRAPPER",
            "LD_PRELOAD",
        ):
            assert env[name] == ""
        assert env["CARGO_TARGET_DIR"].startswith("${{ github.workspace }}/target-")
        library = next(
            entry for entry in job["steps"] if "LIBRARY_PATH=" in entry.get("run", "")
        )
        assert 'test -s "${pythonLocation:?}/lib/libpython3.10.so"' in library["run"]
