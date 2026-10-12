"""Every workflow job that runs pyright provisions Node before it."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
JOBS = [
    (path.name, name, job)
    for path in sorted((ROOT / ".github/workflows").glob("*.yml"))
    for name, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items()
    if any(
        "--project pyrightconfig.json" in step.get("run", "")
        for step in job.get("steps", [])
    )
]


def test_pyright_jobs_are_found() -> None:
    assert {"wheels.yml", "release-staging.yml"} <= {path for path, _, _ in JOBS}


@pytest.mark.parametrize(
    "job", [job for _, _, job in JOBS], ids=[f"{p}:{n}" for p, n, _ in JOBS]
)
def test_setup_node_precedes_pyright(job: dict) -> None:
    steps = job["steps"]
    node = [
        i
        for i, step in enumerate(steps)
        if step.get("uses", "").startswith("actions/setup-node@")
    ]
    pyright = [
        i
        for i, step in enumerate(steps)
        if "--project pyrightconfig.json" in step.get("run", "")
    ]
    assert node and node[0] < pyright[0]
    # setup-node defaults `package-manager-cache` on, which is Actions storage.
    options = steps[node[0]].get("with", {})
    assert "cache" not in options and options.get("package-manager-cache") is False
