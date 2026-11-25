"""Validate and refresh-check the release Python lock files.

Every release Python environment starts from a small exact ``.in`` file and a
committed universal wheel lock.  The lock is the independent hash authority;
the workflow never turns a newly downloaded wheel into its own trust anchor.
"""

from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LOCK_SPECS = (
    (
        Path("crates/atune_py/tests/typing/requirements.in"),
        Path("crates/atune_py/tests/typing/requirements.txt"),
    ),
    (
        Path(".github/release/python-bootstrap-requirements.in"),
        Path(".github/release/python-bootstrap-requirements.txt"),
    ),
    (
        Path(".github/release/python-build-constraints.in"),
        Path(".github/release/python-build-constraints.txt"),
    ),
    (
        Path(".github/release/python-runtime-requirements.in"),
        Path(".github/release/python-runtime-requirements.txt"),
    ),
    (
        Path(".github/release/python-auditwheel-requirements.in"),
        Path(".github/release/python-auditwheel-requirements.txt"),
    ),
    (
        Path(".github/release/python-docs-build-requirements.in"),
        Path(".github/release/python-docs-build-requirements.txt"),
    ),
    (
        Path(".github/release/python-interop-requirements.in"),
        Path(".github/release/python-interop-requirements.txt"),
    ),
    (
        Path(".github/release/python-adoption-requirements.in"),
        Path(".github/release/python-adoption-requirements.txt"),
    ),
    (
        Path(".github/release/python-callback-requirements.in"),
        Path(".github/release/python-callback-requirements.txt"),
    ),
    (
        Path(".github/release/python-benchmark-requirements.in"),
        Path(".github/release/python-benchmark-requirements.txt"),
    ),
    (
        Path(".github/release/python-overhead-requirements.in"),
        Path(".github/release/python-overhead-requirements.txt"),
    ),
    (
        Path(".github/release/sbom-tool-requirements.in"),
        Path(".github/release/sbom-tool-requirements.txt"),
    ),
    (
        Path(".github/release/sbom-validator-requirements.in"),
        Path(".github/release/sbom-validator-requirements.txt"),
    ),
    (
        Path(".github/release/pip-audit-requirements.in"),
        Path(".github/release/pip-audit-requirements.txt"),
    ),
)

# Where every universal resolution starts: CI's CPython 3.10. It is explicit
# because uv otherwise takes the floor from the interpreter it discovers, and on
# a host with uv-managed Pythons that is the newest of them rather than the
# CPython on PATH. The floor is part of each lock's recorded
# compile command.
DEFAULT_PYTHON_FLOOR = "3.10"

# Inputs whose packages need a newer Python than CI's: universal resolution
# starts at this floor instead.
PYTHON_FLOORS = {
    # The rustuna reference wheel requires Python 3.11 or newer.
    Path(".github/release/python-overhead-requirements.in"): "3.11",
    # filelock 4.2.1 requires Python 3.11 or newer; `rust.yml` runs the scan on
    # CPython 3.12.
    Path(".github/release/pip-audit-requirements.in"): "3.11",
}

# CPU torch has platform-specific wheels, so this lock describes the actual
# self-hosted Linux/X64 CPython 3.12 example gate rather than all wheel targets.
CALLBACK_INPUT = Path(".github/release/python-callback-requirements.in")
CALLBACK_ARGS = [
    "--python-version",
    "3.12",
    "--python-platform",
    "x86_64-manylinux_2_28",
    "--index",
    "https://download.pytorch.org/whl/cpu",
    "--index-strategy",
    "unsafe-best-match",
]

COMPAT_BUILD_CONSTRAINTS = Path(".github/release/python-build-constraints-compat.txt")

# The UTC instant every lock resolves at (`--exclude-newer`), shared with the
# documentation lock check and moved forward only on purpose.
EXCLUDE_NEWER = Path(".github/release/python-lock-exclude-newer")
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

DIRECT_LINE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)==([^\s;#]+)(?:\s*;\s*(.+))?$")
LOCK_LINE = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9_.-]*)==([^\s#]+)(?:\s*;[^#]+)?(?:\s*\\)?$"
)
HASH_LINE = re.compile(r"^\s*--hash=sha256:([0-9a-f]{64})\s*\\?\s*$")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_direct(path: Path) -> dict[tuple[str, str | None], str]:
    result: dict[tuple[str, str | None], str] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = DIRECT_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"{path}: line {number} is not an exact pin: {raw!r}")
        raw_name, version, raw_marker = match.groups()
        name = normalize(raw_name)
        marker = None if raw_marker is None else raw_marker.strip()
        key = (name, marker)
        if key in result:
            raise ValueError(f"{path}: duplicate package pin {key!r}")
        result[key] = version
    return result


def parse_lock(path: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    package: tuple[str, str] | None = None
    hashes: list[str] = []

    def finish() -> None:
        if package is None:
            return
        name, version = package
        if not hashes:
            raise ValueError(f"{path}: {name} lacks complete sha256 hashes")
        result.setdefault(name, set()).add(version)

    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        hash_match = HASH_LINE.fullmatch(line)
        if hash_match is not None:
            if package is None:
                raise ValueError(f"{path}: hash without package on line {number}")
            hashes.append(hash_match.group(1))
            continue
        package_match = LOCK_LINE.fullmatch(line)
        if package_match is None:
            raise ValueError(f"{path}: malformed lock line {number}: {raw!r}")
        finish()
        name = normalize(package_match.group(1))
        package = (name, package_match.group(2))
        hashes = []
    finish()
    if not result:
        raise ValueError(f"{path}: no locked packages")
    return result


def exclude_newer(path: Path | None = None) -> str:
    path = ROOT / EXCLUDE_NEWER if path is None else path
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(values) != 1 or TIMESTAMP.fullmatch(values[0]) is None:
        raise ValueError(f"{path}: expected one UTC timestamp, found {values!r}")
    # Reject a well-shaped but impossible instant such as month 13.
    datetime.strptime(values[0], "%Y-%m-%dT%H:%M:%SZ")
    return values[0]


def check_shape(input_path: Path, lock_path: Path) -> list[str]:
    failures: list[str] = []
    if not input_path.is_file():
        return [f"missing direct input: {input_path}"]
    if not lock_path.is_file():
        return [f"missing lock: {lock_path}"]
    try:
        direct = parse_direct(input_path)
    except ValueError as error:
        return [str(error)]
    try:
        locked = parse_lock(lock_path)
    except ValueError as error:
        return [str(error)]
    for (name, _marker), version in direct.items():
        locked_versions = locked.get(name, set())
        if version not in locked_versions:
            failures.append(
                f"{lock_path}: {name} direct pin {version!r} is not locked "
                f"({sorted(locked_versions)!r})"
            )
    return failures


def check_compatibility_constraints() -> list[str]:
    source = ROOT / Path(".github/release/python-build-constraints.in")
    compat = ROOT / COMPAT_BUILD_CONSTRAINTS
    if not compat.is_file():
        return [f"missing compatibility constraints: {compat}"]
    try:
        expected = parse_direct(source)
        actual = parse_direct(compat)
    except ValueError as error:
        return [str(error)]
    if actual != expected:
        return [
            f"{compat}: exact pins differ from {source}: " f"{actual!r} != {expected!r}"
        ]
    return []


def check_freshness(input_path: Path, lock_path: Path) -> list[str]:
    relative_input = input_path.as_posix()
    relative_lock = lock_path.as_posix()
    try:
        cutoff = exclude_newer()
    except (OSError, ValueError) as error:
        return [f"no lock resolution instant: {error}"]
    floor = PYTHON_FLOORS.get(input_path, DEFAULT_PYTHON_FLOOR)
    floor_args = ["--python-version", floor]
    resolution_args = (
        CALLBACK_ARGS if input_path == CALLBACK_INPUT else ["--universal", *floor_args]
    )
    compile_command = " ".join(
        [
            f"uv pip compile --upgrade --exclude-newer {cutoff}",
            (
                "--generate-hashes --only-binary=:all:"
                if input_path == CALLBACK_INPUT
                else "--universal --generate-hashes --only-binary=:all:"
            ),
            *(CALLBACK_ARGS if input_path == CALLBACK_INPUT else floor_args),
            f"{relative_input} --output-file {relative_lock}",
        ]
    )
    with tempfile.TemporaryDirectory(prefix="atune-python-lock-") as directory:
        candidate = Path(directory) / lock_path.name
        command = [
            "uv",
            "pip",
            "compile",
            "--upgrade",
            "--exclude-newer",
            cutoff,
            "--generate-hashes",
            "--only-binary=:all:",
            *resolution_args,
            relative_input,
            "--custom-compile-command",
            compile_command,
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
            return [f"could not run uv for {input_path}: {error}"]
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            return [f"uv lock resolution failed for {input_path}: {detail}"]
        generated = candidate.read_text(encoding="utf-8")
    committed = lock_path.read_text(encoding="utf-8")
    if generated == committed:
        return []
    diff = "".join(
        difflib.unified_diff(
            committed.splitlines(keepends=True),
            generated.splitlines(keepends=True),
            fromfile=str(lock_path),
            tofile="fresh uv resolution",
        )
    )
    return [
        f"{lock_path} is stale; regenerate with `{compile_command}`\n{diff[:12000]}"
    ]


def pip_audit_lock_paths() -> tuple[Path, ...]:
    """Canonical lock paths scanned by CI's pip-audit step."""
    return tuple(lock_path for _, lock_path in LOCK_SPECS) + (
        Path("docs/requirements.txt"),
    )


def check_all_locks() -> list[str]:
    failures = check_compatibility_constraints()
    for input_path, lock_path in LOCK_SPECS:
        failures.extend(check_shape(input_path, lock_path))
    if not failures:
        for input_path, lock_path in LOCK_SPECS:
            failures.extend(check_freshness(input_path, lock_path))
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="check_python_locks.py", description=__doc__)
    parser.add_argument(
        "--list-locks",
        action="store_true",
        help="list canonical lock paths for the CI advisory scan",
    )
    arguments = parser.parse_args(argv)
    if arguments.list_locks:
        for lock_path in pip_audit_lock_paths():
            print(lock_path.as_posix())
        return 0
    failures = check_all_locks()
    if failures:
        for failure in failures:
            print(f"error: {failure}", file=sys.stderr)
        return 1
    print(f"fresh hash-locked release Python inputs: {len(LOCK_SPECS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
