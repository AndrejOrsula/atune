"""Write the slice of a universal hash lock that one CPython version installs.

``pip-audit --no-deps -r <lock>`` skips every line whose environment marker
is false for the interpreter pip-audit itself runs on, so one run audits one
Python's slice of a universal lock and never sees the other forks. This
script evaluates each entry's marker for a given ``python_full_version`` (the
running platform supplies every other marker variable, as it does for
pip-audit) and writes the entries that version installs, markers removed and
hashes kept, so a single pip-audit can audit any version's slice.

Usage: lock_view.py LOCK PYTHON_FULL_VERSION OUTPUT
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from packaging.markers import Marker, default_environment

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


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__.rsplit("\n\n", 1)[-1].strip(), file=sys.stderr)
        return 2
    lock, python_full_version, output = Path(argv[1]), argv[2], Path(argv[3])
    try:
        text, kept = view(lock.read_text(encoding="utf-8"), python_full_version)
    except ValueError as error:
        print(f"{lock}: {error}", file=sys.stderr)
        return 1
    output.write_text(text, encoding="utf-8")
    print(f"{lock}: {kept} entries for CPython {python_full_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
