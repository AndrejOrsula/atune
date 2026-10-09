"""Focused tests for the self-hosted Lychee link check's installation and invocation."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/docs.yml"
RUNNER = ROOT / "docs/_build/run_lychee.sh"


def test_installer_pins_the_static_asset_and_version() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["build"]["steps"]
    install = next(
        step for step in steps if step.get("name") == "install checksum-pinned Lychee"
    )
    assert install["timeout-minutes"] == 5
    assert install["env"] == {
        "LYCHEE_URL": (
            "https://github.com/lycheeverse/lychee/releases/download/"
            "lychee-v0.24.2/lychee-x86_64-unknown-linux-musl.tar.gz"
        ),
        "LYCHEE_SHA256": (
            "73657a111819a30c47c08352896796f23d64e4eb2b3ed39b6d32149241566fc5"
        ),
    }
    script = install["run"]
    for required in (
        'mktemp -d "$RUNNER_TEMP/lychee.XXXXXXXX"',
        "--retry 3",
        "--connect-timeout 15",
        "--retry-max-time 120",
        "--max-time 120",
        "--proto '=https'",
        "--proto-redir '=https'",
        "sha256sum --check --strict",
        "--no-same-owner",
        'member="lychee-x86_64-unknown-linux-musl/lychee"',
        "--strip-components=1",
        'test "$("$lychee" --version)" = "lychee 0.24.2"',
        'printf \'ATUNE_LYCHEE=%s\\n\' "$lychee" >> "$GITHUB_ENV"',
    ):
        assert required in script
    assert script.index("sha256sum") < script.index("tar --extract")

    check = next(
        step for step in steps if step.get("name") == "no broken internal link (lychee)"
    )
    assert check["timeout-minutes"] == 5
    assert check["run"] == 'bash docs/_build/run_lychee.sh "$ATUNE_LYCHEE"'
    assert "lycheeverse/lychee-action" not in "\n".join(
        str(step.get("uses", "")) for step in steps
    )


def fake_lychee(path: Path, exit_code: int = 0) -> Path:
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"export FAKE_LYCHEE_EXIT={exit_code}\n"
        'printf \'%s\\n\' "$*" > "$FAKE_LYCHEE_ARGS"\n'
        "for ((index = 1; index <= $#; index++)); do\n"
        '  if [ "${!index}" = "--output" ]; then\n'
        "    next=$((index + 1))\n"
        '    if [ "${FAKE_LYCHEE_OMIT_REPORT:-0}" -eq 1 ]; then\n'
        "      :\n"
        '    elif [ -n "${FAKE_LYCHEE_REPORT:-}" ]; then\n'
        '      printf \'%s\\n\' "$FAKE_LYCHEE_REPORT" > "${!next}"\n'
        '    elif [ "${FAKE_LYCHEE_EXIT:-0}" -ne 0 ]; then\n'
        '      printf \'{"total":1,"error_map":{"fake-source":[{"url":"missing.html","status":{"text":"missing target"}}]}}\\n\' > "${!next}"\n'
        "    else\n"
        '      printf \'{"total":%s}\\n\' "${FAKE_LYCHEE_TOTAL:-1}" > "${!next}"\n'
        "    fi\n"
        "  fi\n"
        "done\n"
        f"exit {exit_code}\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def run_helper(
    site: Path,
    binary: Path,
    args_file: Path,
    total: int = 1,
    report: str = "",
    omit_report: bool = False,
) -> subprocess.CompletedProcess[str]:
    runner_temp = site.parent / "runner-temp"
    runner_temp.mkdir(exist_ok=True)
    return subprocess.run(
        ["bash", str(RUNNER), str(binary)],
        cwd=site.parent,
        env={
            **os.environ,
            "FAKE_LYCHEE_ARGS": str(args_file),
            "FAKE_LYCHEE_TOTAL": str(total),
            "FAKE_LYCHEE_REPORT": report,
            "FAKE_LYCHEE_OMIT_REPORT": "1" if omit_report else "0",
            "RUNNER_TEMP": str(runner_temp),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def test_helper_accepts_a_nonempty_site_and_preserves_the_measured_scope(
    tmp_path: Path,
) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text('<a href="ok.html">ok</a>\n', encoding="utf-8")
    args_file = tmp_path / "args"
    result = run_helper(site, fake_lychee(tmp_path / "lychee"), args_file)
    assert result.returncode == 0, result.stderr
    args = args_file.read_text(encoding="utf-8").split()
    assert args[:6] == [
        "--offline",
        "--no-progress",
        "--exclude-path",
        "site/api/rust",
        "--exclude-path",
        "site/404.html",
    ]
    assert args[6:8] == ["--format", "json"]
    assert args[8] == "--output"
    assert Path(args[9]).is_file()
    assert args[10] == "site/**/*.html"


def test_helper_propagates_a_checker_failure(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("no links\n", encoding="utf-8")
    result = run_helper(
        site,
        fake_lychee(tmp_path / "lychee", exit_code=7),
        tmp_path / "args",
    )
    assert result.returncode == 7
    assert "missing target" in result.stderr


def test_helper_rejects_a_zero_link_report(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("no links\n", encoding="utf-8")
    args_file = tmp_path / "args"
    result = run_helper(
        site,
        fake_lychee(tmp_path / "lychee"),
        args_file,
        total=0,
    )
    assert result.returncode != 0
    assert "zero links" in result.stderr


@pytest.mark.parametrize("report", ["not json", '{"total":"1"}'])
def test_helper_rejects_malformed_or_noninteger_reports(
    tmp_path: Path,
    report: str,
) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text('<a href="ok.html">ok</a>\n', encoding="utf-8")
    result = run_helper(
        site,
        fake_lychee(tmp_path / "lychee"),
        tmp_path / "args",
        report=report,
    )
    assert result.returncode != 0
    assert "report failed the nonempty-link check" in result.stderr


def test_helper_rejects_a_missing_report(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text('<a href="ok.html">ok</a>\n', encoding="utf-8")
    result = run_helper(
        site,
        fake_lychee(tmp_path / "lychee"),
        tmp_path / "args",
        omit_report=True,
    )
    assert result.returncode != 0
    assert "report failed the nonempty-link check" in result.stderr


def test_helper_rejects_an_empty_site_before_running_the_checker(
    tmp_path: Path,
) -> None:
    site = tmp_path / "site"
    site.mkdir()
    args_file = tmp_path / "args"
    result = run_helper(site, fake_lychee(tmp_path / "lychee"), args_file)
    assert result.returncode != 0
    assert "matched no HTML files" in result.stderr
    assert not args_file.exists()
