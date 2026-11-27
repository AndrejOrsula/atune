"""Focused tests for the hosted Lychee link check's installation and invocation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
import tarfile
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
    script = install["run"]
    for required in (
        "platform=x86_64-unknown-linux-musl",
        "expected_sha256=73657a111819a30c47c08352896796f23d64e4eb2b3ed39b6d32149241566fc5",
        "https://github.com/lycheeverse/lychee/releases/download/"
        "lychee-v0.24.2/lychee-$platform.tar.gz",
        'mktemp -d "$RUNNER_TEMP/lychee.XXXXXXXX"',
        "--retry 3",
        "--connect-timeout 15",
        "--retry-max-time 120",
        "--max-time 120",
        "--proto '=https'",
        "--proto-redir '=https'",
        "sha256sum --check --strict",
        "--no-same-owner",
        'member="lychee-$platform/lychee"',
        "--strip-components=1",
        'test "$("$lychee" --version)" = "lychee 0.24.2"',
        'printf \'ATUNE_LYCHEE=%s\\n\' "$lychee" >> "$GITHUB_ENV"',
    ):
        assert required in script
    assert workflow["jobs"]["build"]["runs-on"] == "ubuntu-24.04"
    assert 'case "$(uname -m)" in' not in script
    assert script.index("sha256sum") < script.index("tar --extract")

    check = next(
        step for step in steps if step.get("name") == "no broken internal link (lychee)"
    )
    assert check["timeout-minutes"] == 5
    assert check["run"] == 'bash docs/_build/run_lychee.sh "$ATUNE_LYCHEE"'
    assert "lycheeverse/lychee-action" not in "\n".join(
        str(step.get("uses", "")) for step in steps
    )


@pytest.mark.parametrize(
    "failure",
    ["", "checksum", "version"],
)
def test_installer_checks_the_pinned_archive_and_fails_closed(
    tmp_path: Path, failure: str
) -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    script = next(
        entry["run"]
        for entry in workflow["jobs"]["build"]["steps"]
        if entry.get("name") == "install checksum-pinned Lychee"
    )
    fixture = tmp_path / "fixture.tar.gz"
    version = "0.24.1" if failure == "version" else "0.24.2"
    body = f"#!/bin/sh\necho 'lychee {version}'\n".encode()
    with tarfile.open(fixture, "w:gz") as archive:
        member = tarfile.TarInfo("lychee-x86_64-unknown-linux-musl/lychee")
        member.size, member.mode = len(body), 0o755
        archive.addfile(member, io.BytesIO(body))
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    if failure != "checksum":
        # Substitute only the fixture digest; run the real checksum and tar.
        script = script.replace(
            "73657a111819a30c47c08352896796f23d64e4eb2b3ed39b6d32149241566fc5",
            digest,
        ).replace(
            "5d0b0e3aeab240f41920c633a6eaf97599be6eedda034b36e858ede7dba5e535",
            digest,
        )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    curl = fake_bin / "curl"
    curl.write_text(
        "#!/bin/sh\n"
        'while [ "$1" != --output ]; do shift; done\n'
        'printf "%s\\n" "$3" > "$RUNNER_TEMP/download-url"\n'
        f'cp {json.dumps(str(fixture))} "$2"\n',
        encoding="utf-8",
    )
    curl.chmod(0o755)
    environment = tmp_path / "environment"
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.defpath}",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_ENV": str(environment),
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert (tmp_path / "download-url").read_text().strip() == (
        "https://github.com/lycheeverse/lychee/releases/download/"
        "lychee-v0.24.2/lychee-x86_64-unknown-linux-musl.tar.gz"
    )
    if failure:
        assert result.returncode != 0
        assert not environment.exists()
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        binary = Path(environment.read_text().strip().removeprefix("ATUNE_LYCHEE="))
        assert binary.is_file() and os.access(binary, os.X_OK)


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


def make_site(tmp_path: Path, html: str | None = None) -> Path:
    site = tmp_path / "site"
    site.mkdir()
    if html is not None:
        (site / "index.html").write_text(html, encoding="utf-8")
    return site


def assert_failed(result: subprocess.CompletedProcess[str], message: str) -> None:
    assert result.returncode != 0
    assert message in result.stderr


def test_helper_accepts_a_nonempty_site_and_preserves_the_measured_scope(
    tmp_path: Path,
) -> None:
    site = make_site(tmp_path, '<a href="ok.html">ok</a>\n')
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
    site = make_site(tmp_path, "no links\n")
    result = run_helper(
        site,
        fake_lychee(tmp_path / "lychee", exit_code=7),
        tmp_path / "args",
    )
    assert result.returncode == 7
    assert "missing target" in result.stderr


def test_helper_rejects_a_zero_link_report(tmp_path: Path) -> None:
    site = make_site(tmp_path, "no links\n")
    args_file = tmp_path / "args"
    result = run_helper(
        site,
        fake_lychee(tmp_path / "lychee"),
        args_file,
        total=0,
    )
    assert_failed(result, "zero links")


@pytest.mark.parametrize("report", ["not json", '{"total":"1"}'])
def test_helper_rejects_malformed_or_noninteger_reports(
    tmp_path: Path,
    report: str,
) -> None:
    site = make_site(tmp_path, '<a href="ok.html">ok</a>\n')
    result = run_helper(
        site,
        fake_lychee(tmp_path / "lychee"),
        tmp_path / "args",
        report=report,
    )
    assert_failed(result, "report failed the nonempty-link check")


def test_helper_rejects_a_missing_report(tmp_path: Path) -> None:
    site = make_site(tmp_path, '<a href="ok.html">ok</a>\n')
    result = run_helper(
        site,
        fake_lychee(tmp_path / "lychee"),
        tmp_path / "args",
        omit_report=True,
    )
    assert_failed(result, "report failed the nonempty-link check")


def test_helper_rejects_an_empty_site_before_running_the_checker(
    tmp_path: Path,
) -> None:
    site = make_site(tmp_path)
    args_file = tmp_path / "args"
    result = run_helper(site, fake_lychee(tmp_path / "lychee"), args_file)
    assert_failed(result, "matched no HTML files")
    assert not args_file.exists()
