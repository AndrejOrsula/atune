"""Write the slice of a universal hash lock that one CPython version installs.

``pip-audit --no-deps -r <lock>`` skips every line whose environment marker
is false for the interpreter pip-audit itself runs on, so one run audits one
Python's slice of a universal lock and never sees the other forks.  This
script evaluates each entry's marker for a given ``python_full_version`` (the
running platform supplies every other marker variable, as it does for
pip-audit) and writes the entries that version installs, markers removed and
hashes kept, so a single pip-audit can audit any version's slice.

Usage: lock_view.py LOCK PYTHON_FULL_VERSION OUTPUT
       lock_view.py LOCK PYTHON_FULL_VERSION OUTPUT --torch-cpu-advisory
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from packaging.markers import Marker, default_environment
from packaging.version import Version

ENTRY = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*==[^\s;#\\]+)\s*(?:;([^#\\]+))?(\\)?$")
VERSION = re.compile(r"^3\.\d+\.\d+$")


def environment(python_full_version: str) -> dict[str, str]:
    """Marker variables of this platform, with the given CPython version."""
    if VERSION.fullmatch(python_full_version) is None:
        raise ValueError(f"not a full CPython 3 version: {python_full_version!r}")
    env = dict(default_environment())
    env["python_full_version"] = python_full_version
    env["python_version"] = ".".join(python_full_version.split(".")[:2])
    return env


def view(lock: str, python_full_version: str) -> tuple[str, int]:
    """The lock's entries that ``python_full_version`` installs, and their count."""
    env = environment(python_full_version)
    out: list[str] = []
    keep = False
    kept = 0
    for number, raw in enumerate(lock.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--hash="):
            if keep:
                out.append(f"    {line}")
            continue
        match = ENTRY.fullmatch(line)
        if match is None:
            raise ValueError(f"line {number} is not a lock entry: {raw!r}")
        requirement, marker, continued = match.groups()
        keep = marker is None or Marker(marker.strip()).evaluate(env)
        if keep:
            out.append(requirement + (" \\" if continued else ""))
            kept += 1
    if kept == 0:
        raise ValueError(
            f"no entry of the lock applies to CPython {python_full_version}"
        )
    return "\n".join(out) + "\n", kept


def torch_cpu_advisory_view(rendered: str) -> str:
    """Map a pinned ``torch==N+cpu`` to public PyPI's ``torch==N``.

    The CPU artifact and its hashes remain in the committed lock. The
    advisory-only view contains each canonical pin without hashes and rewrites
    the CPU local version to PyPI's public ``torch==N``.
    """
    output: list[str] = []
    mappings = 0
    for raw in rendered.splitlines():
        line = raw.strip()
        if not line or line.startswith("--hash="):
            continue
        requirement = line.removesuffix(" \\")
        package, version = requirement.split("==", 1)
        parsed_version = Version(version)
        if package.lower() == "torch":
            if version != f"{parsed_version.public}+cpu":
                raise ValueError(f"unexpected torch local version: {version!r}")
            mappings += 1
            requirement = f"{package}=={parsed_version.public}"
        elif parsed_version.local is not None:
            raise ValueError(f"unsupported local version for {package}: {version!r}")
        output.append(requirement)
    if mappings != 1:
        raise ValueError(f"expected one torch CPU pin, found {mappings}")
    return "\n".join(output) + "\n"


def main(argv: list[str]) -> int:
    options = argv[4:]
    if len(argv) < 4 or options not in ([], ["--torch-cpu-advisory"]):
        print(__doc__.rsplit("\n\n", 1)[-1].strip(), file=sys.stderr)
        return 2
    lock, python_full_version, output = Path(argv[1]), argv[2], Path(argv[3])
    try:
        text, kept = view(lock.read_text(encoding="utf-8"), python_full_version)
        if options:
            text = torch_cpu_advisory_view(text)
    except ValueError as error:
        print(f"{lock}: {error}", file=sys.stderr)
        return 1
    output.write_text(text, encoding="utf-8")
    print(f"{lock}: {kept} entries for CPython {python_full_version}")
    if options:
        print("torch CPU advisory mappings: 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
