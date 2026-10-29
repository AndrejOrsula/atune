"""Regression tests for the self-hosted benchmark harness installation."""

from __future__ import annotations

import os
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
    script: str, *, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/bash", "-c", script],
        cwd=ROOT,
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
    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    stale_venv = runner_temp / "bench-venv"
    stale_metadata = (
        stale_venv / "lib" / "python3.10" / "site-packages" / "alembic-1.20.0.dist-info"
    )
    stale_metadata.mkdir(parents=True)
    sentinel = stale_venv / "user-owned-sentinel"
    sentinel.write_text("preserve me", encoding="utf-8")
    github_output = tmp_path / "github output"
    github_output.write_text("", encoding="utf-8")

    setup_scripts: list[str] = []
    for job_name, install_name in OPTUNA_CASES:
        script = named_step(job_name, install_name)["run"]
        setup_scripts.append(script)

    environment = os.environ.copy()
    environment.pop("LD_PRELOAD", None)
    fake_bin = tmp_path / "fake tools"
    fake_bin.mkdir()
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
    environment["PATH"] = os.pathsep.join((str(fake_bin), os.defpath))
    environment.update(
        RUNNER_TEMP=str(runner_temp),
        GITHUB_OUTPUT=str(github_output),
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
    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    fake_bin = tmp_path / "fake tools"
    fake_bin.mkdir()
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
    github_output = tmp_path / "github output"
    github_output.write_text("", encoding="utf-8")
    environment = {
        **os.environ,
        "PATH": os.pathsep.join((str(fake_bin), os.defpath)),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(github_output),
    }
    environment.pop("LD_PRELOAD", None)

    failed = _run_script(named_step(job_name, install_name)["run"], env=environment)

    assert failed.returncode != 0
    assert github_output.read_text(encoding="utf-8") == ""
