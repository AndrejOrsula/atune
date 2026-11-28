"""Hosted Rust actions keep their pinned compiler inputs explicit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
RUST_TOOLCHAIN_ACTION = (
    "dtolnay/rust-toolchain@df2a88e9fe4098bad09cb42c3dec7187f15861fc"
)
BOOTSTRAP = ".github/release/bootstrap_rustup_path.sh"

# Each tuple is (workflow, job, action index, toolchain, components, targets).
# Keep these compiler, component and cross-target inputs reviewable here; a
# hosted runner installs the selected toolchain directly through the pinned
# action, with no runner-specific PATH bootstrap.
TOOLCHAIN_STEPS = (
    ("rust.yml", "rust_current", 0, "1.100.0", "clippy, rustfmt", ""),
    ("rust.yml", "release_gate", 0, "1.92.0", "", ""),
    (
        "rust.yml",
        "release_portable",
        0,
        "1.92.0",
        "clippy, rustfmt",
        "x86_64-pc-windows-msvc, aarch64-apple-darwin",
    ),
    ("rust.yml", "wasm", 0, "1.92.0", "", "wasm32-unknown-unknown"),
    (
        "rust.yml",
        "gui",
        0,
        "1.95.0",
        "clippy",
        "wasm32-unknown-unknown",
    ),
    ("rust.yml", "coverage", 0, "1.95.0", "llvm-tools-preview", ""),
    ("rust.yml", "slow", 0, "1.92.0", "", ""),
    ("rust.yml", "live", 0, "1.92.0", "", ""),
    ("rust.yml", "deny", 0, "1.92.0", "", ""),
    ("docs.yml", "build", 0, "nightly-2026-11-24", "", ""),
    (
        "docs.yml",
        "build",
        1,
        "1.95.0",
        "",
        "wasm32-unknown-unknown",
    ),
    ("docs.yml", "build", 2, "1.92.0", "", ""),
    ("bench.yml", "regression", 0, "1.92.0", "", ""),
    ("bench.yml", "kurobako", 0, "1.100.0", "", ""),
    ("bench.yml", "page", 0, "1.100.0", "", ""),
    ("release-staging.yml", "preflight", 0, "${{ matrix.rust }}", "", ""),
    ("release-staging.yml", "deny", 0, "1.92.0", "", ""),
    (
        "release-staging.yml",
        "assemble",
        0,
        "nightly-2026-11-24",
        "",
        "",
    ),
    (
        "release-staging.yml",
        "assemble",
        1,
        "1.95.0",
        "",
        "wasm32-unknown-unknown",
    ),
    (
        "release-staging.yml",
        "assemble",
        2,
        "1.100.0",
        "rustfmt",
        "wasm32-unknown-unknown",
    ),
    (
        "wheels.yml",
        "abi3-wheels",
        0,
        "1.100.0",
        "",
        "${{ matrix.platform.target }}",
    ),
    ("wheels.yml", "sdist", 0, "1.100.0", "", ""),
    ("cli.yml", "build", 0, "1.100.0", "", "${{ matrix.platform.target }}"),
    ("crates.yml", "publish", 0, "1.100.0", "", ""),
)


def workflow(name: str) -> dict[str, Any]:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_workflows_do_not_use_the_runner_specific_rustup_bootstrap() -> None:
    references = [
        path.name
        for path in sorted(WORKFLOWS.glob("*.yml"))
        if BOOTSTRAP in path.read_text(encoding="utf-8")
    ]
    assert not references, f"bootstrap references remain: {references}"
    assert not (ROOT / BOOTSTRAP).exists()


def test_release_rustdoc_keeps_warnings_and_source_free_output() -> None:
    job = workflow("release-staging.yml")["jobs"]["assemble"]
    step = next(
        step
        for step in job["steps"]
        if step.get("name") == "build rustdoc and the WASM demo"
    )
    run = step["run"]
    assert "RUSTDOCFLAGS='-D warnings -Zunstable-options --html-no-source' \\" in run
    assert (
        'cargo +"$RUST_NIGHTLY" doc --locked --workspace --all-features --no-deps'
        in run
    )


@pytest.mark.parametrize(
    ("name", "job_name", "action_index", "toolchain", "components", "targets"),
    TOOLCHAIN_STEPS,
    ids=[f"{name}:{job}:{index}" for name, job, index, *_ in TOOLCHAIN_STEPS],
)
def test_hosted_toolchain_action_keeps_its_pinned_inputs(
    name: str,
    job_name: str,
    action_index: int,
    toolchain: str,
    components: str,
    targets: str,
) -> None:
    job = workflow(name)["jobs"][job_name]
    actions = [
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("dtolnay/rust-toolchain@")
    ]
    step = actions[action_index]
    assert step["uses"] == RUST_TOOLCHAIN_ACTION
    inputs = step["with"]
    expected_toolchain = (
        toolchain
        if toolchain.startswith("${{")
        else _workflow_toolchain_expression(name, job_name, toolchain)
    )
    assert inputs["toolchain"] == expected_toolchain
    assert inputs.get("components", "") == components
    assert inputs.get("targets", "") == targets


def _workflow_toolchain_expression(name: str, job_name: str, version: str) -> str:
    """Resolve the declared selector that carries a pinned toolchain version."""
    document = workflow(name)
    scopes = (document["jobs"][job_name].get("env", {}), document.get("env", {}))
    selectors = {
        key for scope in scopes for key, value in scope.items() if value == version
    }
    assert len(selectors) == 1, (name, job_name, version, selectors)
    selector = selectors.pop()
    return f"${{{{ env.{selector} }}}}"


def test_preflight_matrix_checks_both_compiler_versions_on_all_hosted_arches() -> None:
    matrix = workflow("release-staging.yml")["jobs"]["preflight"]["strategy"]["matrix"][
        "include"
    ]
    expected = {
        (os_name, version)
        for os_name in (
            "linux-x86_64",
            "linux-aarch64",
            "macos-x86_64",
            "macos-aarch64",
            "windows-x86_64",
        )
        for version in ("1.92.0", "1.100.0")
    }
    assert {(row["os"], row["rust"]) for row in matrix} == expected


def test_wheel_matrix_installs_each_native_rust_target() -> None:
    platforms = workflow("wheels.yml")["jobs"]["abi3-wheels"]["strategy"]["matrix"][
        "platform"
    ]
    assert {row["target"] for row in platforms} == {
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-apple-darwin",
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
    }
