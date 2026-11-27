"""Contract and runtime tests for the hosted benchmark workflow."""

from __future__ import annotations

import hashlib
import os
import shlex
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/bench.yml"
PIN = "0.2.10"

INSTALL_CASES = (
    ("kurobako", "install kurobako (best-effort)", True),
    ("page", "install kurobako", False),
)

OPTUNA_CASES = (
    ("kurobako", "install the Optuna reference arm"),
    ("page", "install the Optuna reference arm"),
)


def workflow() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def named_step(job_name: str, step_name: str) -> dict[str, Any]:
    steps = workflow()["jobs"][job_name]["steps"]
    matches = [step for step in steps if step.get("name") == step_name]
    assert len(matches) == 1
    return matches[0]


def step_index(job_name: str, step_name: str) -> int:
    steps = workflow()["jobs"][job_name]["steps"]
    return next(
        index for index, step in enumerate(steps) if step.get("name") == step_name
    )


@pytest.mark.parametrize("job_name, install_name, optional", INSTALL_CASES)
def test_kurobako_install_uses_a_task_root_and_publishes_path(
    job_name: str, install_name: str, optional: bool
) -> None:
    install = named_step(job_name, install_name)
    verify = named_step(job_name, "verify kurobako installation")
    install_script = install["run"]
    verify_script = verify["run"]

    assert "cargo install kurobako --version 0.2.10 --locked" in install_script
    assert '--root "$kurobako_root"' in install_script
    assert (
        'printf \'%s\\n\' "$kurobako_root/bin" >> "${GITHUB_PATH:?}"' in install_script
    )
    assert 'kurobako_root="$RUNNER_TEMP/atune-kurobako"' in install_script
    assert f'test "$(kurobako --version)" = "kurobako {PIN}"' in verify_script
    assert (
        'test "$(command -v kurobako)" = "$kurobako_root/bin/kurobako"' in verify_script
    )
    assert 'kurobako_root="$RUNNER_TEMP/atune-kurobako"' in verify_script
    assert step_index(job_name, "verify kurobako installation") > step_index(
        job_name, install_name
    )

    if optional:
        assert install["id"] == "install"
        assert install["continue-on-error"] is True
        assert verify["if"] == "steps.install.outputs.installed == 'true'"
    else:
        assert "continue-on-error" not in install
        assert "if" not in verify


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _fake_cargo(path: Path) -> Path:
    _write_executable(
        path,
        r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" > "${FAKE_CARGO_ARGS:?}"
if [[ "${FAKE_CARGO_FAIL:-0}" == 1 ]]; then
    exit 42
fi
root=
while (($#)); do
    if [[ "$1" == --root ]]; then
        root=$2
        shift 2
    else
        shift
    fi
done
root=${root:-${FAKE_CARGO_DEFAULT_ROOT:?}}
mkdir -p "$root/bin"
if [[ "${FAKE_CARGO_SKIP_BINARY:-0}" != 1 ]]; then
    cat > "$root/bin/kurobako" <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --version ]]; then
    printf 'kurobako %s\n' "${FAKE_KUROBAKO_VERSION:-0.2.10}"
fi
SCRIPT
    chmod +x "$root/bin/kurobako"
fi
""",
    )
    return path


def _run_script(
    script: str, *, env: dict[str, str], cwd: Path = ROOT
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/bash", "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def _install_environment(tmp_path: Path) -> tuple[dict[str, str], Path, Path, Path]:
    runner_temp = tmp_path / "runner temp with spaces"
    runner_temp.mkdir(parents=True)
    fake_bin = tmp_path / "fake tools"
    fake_bin.mkdir()
    stale_bin = tmp_path / "stale ambient kurobako"
    stale_bin.mkdir()
    _write_executable(
        stale_bin / "kurobako",
        "#!/usr/bin/env bash\nprintf 'kurobako 0.1.0\\n'\n",
    )
    cargo_args = tmp_path / "cargo args"
    github_path = tmp_path / "github path"
    github_output = tmp_path / "github output"
    _fake_cargo(fake_bin / "cargo")
    environment = {
        **os.environ,
        "RUNNER_TEMP": str(runner_temp),
        "FAKE_CARGO_ARGS": str(cargo_args),
        "FAKE_CARGO_DEFAULT_ROOT": str(tmp_path / "cargo default root"),
        "GITHUB_PATH": str(github_path),
        "GITHUB_OUTPUT": str(github_output),
        # The three runner files bench.yml writes all come from here, never
        # from the caller's environment, so the steps run the same off a runner.
        "GITHUB_STEP_SUMMARY": str(tmp_path / "github step summary"),
        # The stale executable must lose to the path published by the install
        # step, just as it would on a runner with an old ambient cargo install.
        "PATH": os.pathsep.join((str(stale_bin), str(fake_bin), os.defpath)),
    }
    return environment, cargo_args, github_path, runner_temp


def _next_step_environment(
    environment: dict[str, str], github_path: Path
) -> dict[str, str]:
    published = github_path.read_text(encoding="utf-8").splitlines()
    return {
        **environment,
        # GitHub prepends entries written to GITHUB_PATH for later steps.
        "PATH": os.pathsep.join((*published, environment["PATH"])),
    }


@pytest.mark.parametrize("job_name, install_name, optional", INSTALL_CASES)
def test_extracted_install_and_verify_steps_work_without_a_benchmark(
    tmp_path: Path, job_name: str, install_name: str, optional: bool
) -> None:
    environment, cargo_args, github_path, runner_temp = _install_environment(tmp_path)
    install = named_step(job_name, install_name)
    verify = named_step(job_name, "verify kurobako installation")

    installed = _run_script(install["run"], env=environment)
    assert installed.returncode == 0, installed.stdout + installed.stderr
    assert "--root" in cargo_args.read_text(encoding="utf-8").splitlines()
    assert (
        str(runner_temp / "atune-kurobako")
        in cargo_args.read_text(encoding="utf-8").splitlines()
    )
    assert github_path.read_text(encoding="utf-8").splitlines() == [
        str(runner_temp / "atune-kurobako" / "bin")
    ]

    verified = _run_script(
        verify["run"], env=_next_step_environment(environment, github_path)
    )
    assert verified.returncode == 0, verified.stdout + verified.stderr
    if optional:
        assert "installed=true" in Path(environment["GITHUB_OUTPUT"]).read_text(
            encoding="utf-8"
        )


@pytest.mark.parametrize("failure", ["missing", "wrong-version"])
def test_extracted_verify_step_rejects_missing_or_wrong_kurobako(
    tmp_path: Path, failure: str
) -> None:
    environment, _, github_path, _ = _install_environment(tmp_path)
    install = named_step("page", "install kurobako")
    verify = named_step("page", "verify kurobako installation")
    if failure == "missing":
        environment["FAKE_CARGO_SKIP_BINARY"] = "1"
    else:
        environment["FAKE_KUROBAKO_VERSION"] = "0.2.9"

    installed = _run_script(install["run"], env=environment)
    assert installed.returncode == 0, installed.stdout + installed.stderr
    rejected = _run_script(
        verify["run"], env=_next_step_environment(environment, github_path)
    )
    assert rejected.returncode != 0


def test_smoke_install_failure_is_optional_but_page_install_failure_is_required(
    tmp_path: Path,
) -> None:
    smoke_environment, _, smoke_path, _ = _install_environment(tmp_path / "smoke")
    smoke_environment["FAKE_CARGO_FAIL"] = "1"
    smoke = _run_script(
        named_step("kurobako", "install kurobako (best-effort)")["run"],
        env=smoke_environment,
    )
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr
    assert "installed=false" in Path(smoke_environment["GITHUB_OUTPUT"]).read_text(
        encoding="utf-8"
    )
    assert "Live benchmark skipped" in Path(
        smoke_environment["GITHUB_STEP_SUMMARY"]
    ).read_text(encoding="utf-8")
    assert not smoke_path.exists()

    page_environment, _, _, _ = _install_environment(tmp_path / "page")
    page_environment["FAKE_CARGO_FAIL"] = "1"
    page = _run_script(
        named_step("page", "install kurobako")["run"], env=page_environment
    )
    assert page.returncode != 0


def test_optuna_setup_allocates_distinct_venvs_and_preserves_stale_environment(
    tmp_path: Path,
) -> None:
    environment, fake_bin, runner_temp, github_output = _optuna_environment(tmp_path)
    stale_venv = runner_temp / "bench-venv"
    stale_metadata = (
        stale_venv / "lib" / "python3.10" / "site-packages" / "alembic-1.20.0.dist-info"
    )
    stale_metadata.mkdir(parents=True)
    sentinel = stale_venv / "user-owned-sentinel"
    sentinel.write_text("preserve me", encoding="utf-8")
    setup_scripts: list[str] = []
    for job_name, install_name in OPTUNA_CASES:
        script = named_step(job_name, install_name)["run"]
        setup_scripts.append(script)

    _write_executable(
        fake_bin / "python",
        r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" != "-m" || "$2" != "venv" ]]; then
    exit 41
fi
venv=$3
mkdir -p "$venv/bin"
cat > "$venv/bin/pip" <<'PIP'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == "install" ]]
[[ "$*" == *".github/release/python-benchmark-requirements.txt"* ]]
if [[ "${FAKE_PIP_FAIL:-0}" == 1 ]]; then
    exit 42
fi
PIP
cat > "$venv/bin/python" <<'PYTHON'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == "-c" ]]
[[ "$2" == "import optuna, kurobako, cmaes, scipy, numpy" ]]
PYTHON
chmod +x "$venv/bin/pip" "$venv/bin/python"
""",
    )
    for script in setup_scripts:
        for _ in range(2):
            setup = _run_script(script, env=environment)
            assert setup.returncode == 0, setup.stdout + setup.stderr

    published = [
        line.partition("=")[2]
        for line in github_output.read_text(encoding="utf-8").splitlines()
        if line.startswith("python=")
    ]
    assert len(published) == len(setup_scripts) * 2
    assert len(published) == len(set(published))
    assert all(Path(path).is_absolute() for path in published)
    assert all(Path(path).is_file() and os.access(path, os.X_OK) for path in published)
    assert all(Path(path).parents[3] == runner_temp for path in published)
    assert stale_metadata.is_dir()
    assert sentinel.read_text(encoding="utf-8") == "preserve me"


@pytest.mark.parametrize("job_name, install_name", OPTUNA_CASES)
def test_optuna_install_failure_does_not_publish_python(
    tmp_path: Path, job_name: str, install_name: str
) -> None:
    environment, fake_bin, _, github_output = _optuna_environment(tmp_path)
    _write_executable(
        fake_bin / "python",
        r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == "-m" && "$2" == "venv" ]]; then
    venv=$3
    mkdir -p "$venv/bin"
    printf '#!/usr/bin/env bash\nexit 42\n' > "$venv/bin/pip"
    printf '#!/usr/bin/env bash\nexit 0\n' > "$venv/bin/python"
    chmod +x "$venv/bin/pip" "$venv/bin/python"
    exit 0
fi
exit 41
""",
    )
    failed = _run_script(named_step(job_name, install_name)["run"], env=environment)

    assert failed.returncode != 0
    assert github_output.read_text(encoding="utf-8") == ""


def _artifact_environment(tmp_path: Path, *, runner_temp: Path) -> dict[str, str]:
    runner_temp.mkdir(parents=True, exist_ok=True)
    return {
        **os.environ,
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "github summary"),
    }


def _optuna_environment(
    tmp_path: Path,
) -> tuple[dict[str, str], Path, Path, Path]:
    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    fake_bin = tmp_path / "fake tools"
    fake_bin.mkdir()
    github_output = tmp_path / "github output"
    github_output.write_text("", encoding="utf-8")
    environment = {
        **os.environ,
        "PATH": os.pathsep.join((str(fake_bin), os.defpath)),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(github_output),
    }
    environment.pop("LD_PRELOAD", None)
    return environment, fake_bin, runner_temp, github_output


def _verify_checksums(evidence: Path, names: tuple[str, ...]) -> None:
    manifest = evidence / "SHA256SUMS"
    entries = [line.split(maxsplit=1) for line in manifest.read_text().splitlines()]
    assert {name for _, name in entries} == set(names)
    for digest, name in entries:
        assert hashlib.sha256((evidence / name).read_bytes()).hexdigest() == digest


def _write_page_evidence_inputs(runner_temp: Path, docs_text: str) -> Path:
    candidate = runner_temp / "atune-benchmark-page"
    candidate.mkdir(parents=True)
    contents = {
        "summary.json": '{"run":"fixture"}\n',
        "benchmark.html": "<html>fixture</html>\n",
        "report.md": "# Report\n",
    }
    for name, body in contents.items():
        (candidate / name).write_text(body, encoding="utf-8")
    (candidate / "secret-not-an-artifact.txt").write_text("private", encoding="utf-8")
    (runner_temp / "atune-benchmark-docs.md").write_text(docs_text, encoding="utf-8")
    return candidate


def test_curve_evidence_preparation_replaces_stale_outputs_on_rerun(
    tmp_path: Path,
) -> None:
    cwd = tmp_path / "job workspace"
    cwd.mkdir()
    curves = cwd / "curves.txt"
    curves.write_text("curve data\n", encoding="utf-8")
    environment = _artifact_environment(tmp_path, runner_temp=tmp_path / "runner temp")
    prepare = named_step("regression", "prepare benchmark evidence")["run"]

    complete = _run_script(prepare, env=environment, cwd=cwd)
    evidence = cwd / "benchmark-evidence" / "regression"
    assert complete.returncode == 0, complete.stdout + complete.stderr
    _verify_checksums(evidence, ("curves.txt",))

    curves.unlink()
    missing = _run_script(prepare, env=environment, cwd=cwd)

    assert missing.returncode != 0
    assert not (evidence / "curves.txt").exists()
    assert not (evidence / "SHA256SUMS").exists()
    assert (evidence / "STATUS.txt").is_file()


def test_page_evidence_preparation_copies_only_expected_products_and_checksums(
    tmp_path: Path,
) -> None:
    runner_temp = tmp_path / "runner temp"
    _write_page_evidence_inputs(runner_temp, "# Generated benchmarks\n")
    docs = runner_temp / "atune-benchmark-docs.md"

    cwd = tmp_path / "job workspace"
    cwd.mkdir()
    environment = _artifact_environment(tmp_path, runner_temp=runner_temp)
    step = named_step("page", "prepare generated page evidence")
    prepared = _run_script(step["run"], env=environment, cwd=cwd)

    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    evidence = cwd / "benchmark-evidence" / "page"
    assert {path.name for path in evidence.iterdir()} == {
        "summary.json",
        "benchmark.html",
        "report.md",
        "benchmarks.md",
        "SHA256SUMS",
    }
    assert (evidence / "benchmarks.md").read_text(encoding="utf-8") == docs.read_text(
        encoding="utf-8"
    )
    _verify_checksums(
        evidence,
        ("summary.json", "benchmark.html", "report.md", "benchmarks.md"),
    )


def test_page_evidence_preparation_fails_and_records_partial_outputs(
    tmp_path: Path,
) -> None:
    runner_temp = tmp_path / "runner temp"
    candidate = _write_page_evidence_inputs(runner_temp, "# Partial docs\n")
    cwd = tmp_path / "job workspace"
    cwd.mkdir()
    environment = _artifact_environment(tmp_path, runner_temp=runner_temp)

    prepare = named_step("page", "prepare generated page evidence")["run"]
    complete = _run_script(
        prepare,
        env=environment,
        cwd=cwd,
    )
    assert complete.returncode == 0, complete.stdout + complete.stderr
    evidence = cwd / "benchmark-evidence" / "page"
    assert (evidence / "SHA256SUMS").is_file()

    (candidate / "benchmark.html").unlink()
    partial = _run_script(prepare, env=environment, cwd=cwd)

    assert partial.returncode != 0
    assert (evidence / "summary.json").is_file()
    assert (evidence / "report.md").is_file()
    assert not (evidence / "benchmark.html").exists()
    assert not (evidence / "SHA256SUMS").exists()
    status = (evidence / "STATUS.txt").read_text(encoding="utf-8")
    assert "benchmark.html" in status
    assert {path.name for path in evidence.iterdir()} == {
        "summary.json",
        "report.md",
        "benchmarks.md",
        "STATUS.txt",
    }


def test_kurobako_evidence_preparation_reports_optional_skip_and_rejects_partial_run(
    tmp_path: Path,
) -> None:
    cwd = tmp_path / "job workspace"
    cwd.mkdir()
    runner_temp = tmp_path / "runner temp"
    environment = _artifact_environment(tmp_path, runner_temp=runner_temp)
    prepare = named_step("kurobako", "prepare kurobako evidence")["run"]

    skipped = _run_script(
        prepare.replace("${{ steps.install.outputs.installed }}", "false"),
        env=environment,
        cwd=cwd,
    )
    assert skipped.returncode == 0, skipped.stdout + skipped.stderr
    skipped_evidence = cwd / "benchmark-evidence" / "kurobako"
    assert (skipped_evidence / "STATUS.txt").read_text(encoding="utf-8").find(
        "no live benchmark evidence"
    ) >= 0

    kuro_out = runner_temp / "kurobako-out"
    kuro_out.mkdir()
    (kuro_out / "report.md").write_text("# Report\n", encoding="utf-8")
    (kuro_out / "summary.json").write_text("{}\n", encoding="utf-8")
    (kuro_out / "benchmark.html").write_text(
        "<html>complete</html>\n", encoding="utf-8"
    )
    installed_prepare = prepare.replace(
        "${{ steps.install.outputs.installed }}", "true"
    )
    completed = _run_script(installed_prepare, env=environment, cwd=cwd)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (skipped_evidence / "SHA256SUMS").is_file()

    (kuro_out / "benchmark.html").unlink()
    partial = _run_script(
        installed_prepare,
        env=environment,
        cwd=cwd,
    )
    assert partial.returncode != 0
    status = (skipped_evidence / "STATUS.txt").read_text(encoding="utf-8")
    assert "benchmark.html" in status
    assert not (skipped_evidence / "benchmark.html").exists()
    assert not (skipped_evidence / "SHA256SUMS").exists()


def test_workflow_uses_hosted_x64_and_public_run_artifacts() -> None:
    document = workflow()
    configured_events = document.get("on", document.get(True, {}))
    assert set(configured_events) == {"schedule", "workflow_dispatch"}
    for job in document["jobs"].values():
        assert job["runs-on"] == "ubuntu-24.04"
        assert "bootstrap_rustup_path.sh" not in str(job)

    uploads = [
        step
        for job in document["jobs"].values()
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/upload-artifact@")
    ]
    assert uploads
    assert all(step["with"]["retention-days"] == 30 for step in uploads)
    assert all(
        "${{ github.run_id }}-${{ github.run_attempt }}" in step["with"]["name"]
        for step in uploads
    )
    assert all(
        step["with"]["path"].startswith("benchmark-evidence/") for step in uploads
    )
    assert all(".." not in step["with"]["path"] for step in uploads)
    strict = [step for step in uploads if not step.get("continue-on-error")]
    diagnostics = [
        step
        for step in uploads
        if "failure()" in step.get("if", "") or "cancelled()" in step.get("if", "")
    ]
    assert strict
    assert all(step["with"]["if-no-files-found"] == "error" for step in strict)
    assert all(step.get("continue-on-error") is True for step in diagnostics)
    assert all(step["with"]["if-no-files-found"] == "warn" for step in diagnostics)


def test_page_summary_download_instructions_work_from_repository_root(
    tmp_path: Path,
) -> None:
    _write_page_evidence_inputs(tmp_path, "# Regenerated benchmarks\n")
    summary = tmp_path / "step summary.md"
    env = dict(
        os.environ,
        RUNNER_TEMP=str(tmp_path),
        GITHUB_STEP_SUMMARY=str(summary),
        GITHUB_RUN_ID="4182",
        GITHUB_RUN_ATTEMPT="3",
    )
    step = named_step("page", "compare generated outputs against the committed set")
    rendered = _run_script(step["run"], env=env)
    assert rendered.returncode == 0, rendered.stdout + rendered.stderr
    block = summary.read_text(encoding="utf-8").split("```\n")[1]
    artifact = "benchmark-page-4182-3"
    assert [shlex.split(command) for command in block.splitlines()] == [
        ["gh", "run", "download", "4182", "--name", artifact, "--dir", artifact],
        [
            "cp",
            f"{artifact}/summary.json",
            f"{artifact}/benchmark.html",
            "crates/atune_bench/bench/",
        ],
        ["cp", f"{artifact}/benchmarks.md", "docs/explanation/benchmarks.md"],
    ]
