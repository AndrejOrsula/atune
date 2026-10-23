"""Check that the universal documentation lock is current and hash-pinned.

``requirements.in`` is the deliberately small direct input, and
``requirements-constraints.txt`` bounds transitive packages that a direct
input cannot use yet. ``requirements.txt`` is generated from both with uv's
universal resolver and carries hashes for every supported distribution. This command resolves into a temporary file and never
rewrites the checked-in lock, so a stale lock is a hard failure in CI.
"""

from __future__ import annotations

import difflib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "docs" / "requirements.in"
LOCK = ROOT / "docs" / "requirements.txt"
CONSTRAINTS = ROOT / "docs" / "requirements-constraints.txt"
# The resolution floor is the abi3 floor CI's docs jobs run on. Without
# it, uv resolves for whichever interpreter it finds first, and a runner that
# also holds a newer managed Python resolves a different lock.
PYTHON_FLOOR = "3.10"
COMPILE_COMMAND = (
    "uv pip compile --upgrade --universal --python-version 3.10 --generate-hashes "
    "--constraint docs/requirements-constraints.txt "
    "docs/requirements.in --output-file docs/requirements.txt"
)
PACKAGE_LINE = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9_.-]*)==[^\s#]+(?:\s*;.*)?(?:\s*\\)?$"
)
DIRECT_LINE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)(?:\[[^]]+\])?==([^\s#]+)$")


def _name(value: str) -> str:
    """Return a PEP 503-normalized package name."""

    return re.sub(r"[-_.]+", "-", value).lower()


def direct_requirements(text: str) -> dict[str, str]:
    """Read exact direct pins, rejecting options and unpinned entries."""

    result: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = DIRECT_LINE.fullmatch(line)
        if match is None:
            raise ValueError(
                f"{INPUT}: line {number} is not an exact package pin: {raw!r}"
            )
        name, version = _name(match.group(1)), match.group(2)
        if name in result:
            raise ValueError(f"{INPUT}: duplicate package {name!r}")
        result[name] = version
    return result


def lock_requirements(text: str) -> dict[str, set[str]]:
    """Read package pins from a generated requirements lock."""

    result: dict[str, set[str]] = {}
    markers: dict[str, set[str | None]] = {}
    blocks = re.split(r"(?m)(?=^[A-Za-z0-9][A-Za-z0-9_.-]*==)", text)
    for block in blocks:
        first = block.splitlines()[0].strip() if block.splitlines() else ""
        if not first or first.startswith("#"):
            continue
        match = PACKAGE_LINE.fullmatch(first)
        if match is None:
            raise ValueError(f"{LOCK}: malformed requirement line: {first!r}")
        name = _name(match.group(1))
        record = " ".join(first.removesuffix("\\").split())
        marker = " ".join(record.split(";", 1)[1].split()) if ";" in record else None
        if name in markers and (
            marker is None or None in markers[name] or marker in markers[name]
        ):
            raise ValueError(f"{LOCK}: duplicate package {name!r}")
        if "--hash=sha256:" not in block:
            raise ValueError(f"{LOCK}: {name} has no sha256 distribution hash")
        version = first.split("==", 1)[1].split(";", 1)[0].rstrip(" \\")
        result.setdefault(name, set()).add(version)
        markers.setdefault(name, set()).add(marker)
    return result


def check_shape() -> list[str]:
    """Validate direct pins, lock hashes, and universal resolver metadata."""

    failures: list[str] = []
    if not INPUT.is_file():
        return [f"missing direct input: {INPUT}"]
    if not LOCK.is_file():
        return [f"missing generated lock: {LOCK}"]
    if not CONSTRAINTS.is_file():
        return [f"missing transitive constraints: {CONSTRAINTS}"]
    try:
        direct = direct_requirements(INPUT.read_text(encoding="utf-8"))
    except ValueError as error:
        failures.append(str(error))
        direct = {}
    try:
        locked = lock_requirements(LOCK.read_text(encoding="utf-8"))
    except ValueError as error:
        failures.append(str(error))
        locked = {}
    if len(direct) != 4:
        failures.append(
            f"{INPUT} must contain exactly four direct pins, found {len(direct)}"
        )
    for name, version in direct.items():
        if locked.get(name, set()) != {version}:
            failures.append(
                f"{name} direct pin {version!r} does not match locked versions in "
                f"{LOCK} ({locked.get(name)!r})"
            )
    if (
        "--universal"
        not in LOCK.read_text(encoding="utf-8", errors="replace").splitlines()[1:2]
    ):
        # The generated header is checked again below; this message catches a
        # hand-written lock before doing a network resolution.
        header = LOCK.read_text(encoding="utf-8", errors="replace")[:500]
        if "universal" not in header:
            failures.append(f"{LOCK} is not marked as a universal uv resolution")
    return failures


def check_freshness() -> list[str]:
    """Resolve into a temporary file and compare bytes with the committed lock."""

    with tempfile.TemporaryDirectory(prefix="atune-docs-lock-") as directory:
        candidate = Path(directory) / "requirements.txt"
        command = [
            "uv",
            "pip",
            "compile",
            "--upgrade",
            "--universal",
            "--python-version",
            PYTHON_FLOOR,
            "--generate-hashes",
            "--constraint",
            "docs/requirements-constraints.txt",
            "docs/requirements.in",
            "--custom-compile-command",
            COMPILE_COMMAND,
            "--output-file",
            str(candidate),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError as error:
            return [f"could not run {' '.join(command[:2])}: {error}"]
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            return [
                f"uv lock resolution failed (exit {completed.returncode}): {detail}"
            ]
        generated = candidate.read_text(encoding="utf-8")
    committed = LOCK.read_text(encoding="utf-8")
    if generated == committed:
        return []
    try:
        lock_name = LOCK.relative_to(ROOT)
    except ValueError:
        lock_name = LOCK
    diff = "".join(
        difflib.unified_diff(
            committed.splitlines(keepends=True),
            generated.splitlines(keepends=True),
            fromfile=str(lock_name),
            tofile="fresh uv resolution",
        )
    )
    return [f"{LOCK} is stale; regenerate with `{COMPILE_COMMAND}`\n{diff[:12000]}"]


def main() -> int:
    """Run shape and resolver checks, returning a shell-friendly status."""

    failures = check_shape()
    if not failures:
        failures.extend(check_freshness())
    if failures:
        for failure in failures:
            print(f"error: {failure}", file=sys.stderr)
        return 1
    print(f"fresh universal docs lock: {LOCK.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
