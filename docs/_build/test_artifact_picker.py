"""The workflows' inline `python -c` picker finds exactly one built artifact."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PICKER = re.compile(r"python3? -c '([^']*expected one[^']*)'")
SNIPPETS = [
    (path.name, line_number, match.group(1))
    for path in sorted((ROOT / ".github/workflows").glob("*.yml"))
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
    for match in PICKER.finditer(line)
]


GENERIC = [
    (name, line, code)
    for name, line, code in SNIPPETS
    if "glob(sys.argv[2]) if x.is_file()" in code
]


def test_pickers_are_found() -> None:
    assert {"wheels.yml", "release-staging.yml"} <= {name for name, _, _ in GENERIC}


@pytest.mark.parametrize(
    "name, line, code", SNIPPETS, ids=[f"{n}:{l}" for n, l, _ in SNIPPETS]
)
def test_picker_never_raises_a_conditional(name: str, line: int, code: str) -> None:
    # `raise X if c else print(...)` parses as `raise (X if c else print(...))`,
    # which raises None, and so fails, exactly when one artifact was found.
    assert not re.search(r"raise \w+\([^)]*\) if ", code), f"{name}:{line}"


@pytest.mark.parametrize(
    "code", [code for _, _, code in GENERIC], ids=[f"{n}:{l}" for n, l, _ in GENERIC]
)
def test_picker_prints_one_match_and_rejects_others(tmp_path: Path, code: str) -> None:
    def pick() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", code, str(tmp_path), "*.whl"],
            capture_output=True,
            text=True,
            check=False,
        )

    none = pick()
    assert none.returncode == 1 and "expected one *.whl, got 0" in none.stderr
    (tmp_path / "a.whl").touch()
    one = pick()
    assert one.returncode == 0, one.stderr
    assert one.stdout.strip() == str(tmp_path / "a.whl")
    (tmp_path / "b.whl").touch()
    two = pick()
    assert two.returncode == 1 and "expected one *.whl, got 2" in two.stderr
