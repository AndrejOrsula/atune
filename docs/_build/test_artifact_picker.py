"""Check artifact selection and installed package identity in release workflows."""

from __future__ import annotations

import re
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType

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


@pytest.mark.parametrize(
    "artifact, name, version, compiled, matches",
    [
        ("atune-1.2.3-cp310-abi3-win_amd64.whl", "Atune", "1.2.3", "1.2.3", True),
        ("atune-1.2.3.tar.gz", "atune", "1.2.3", "1.2.3", True),
        ("atune-1.2.3.tar.gz", "other", "1.2.3", "1.2.3", False),
        ("atune-1.2.3.tar.gz", "atune", "1.2.4", "1.2.3", False),
        ("atune-1.2.3.tar.gz", "atune", "1.2.3", "1.2.4", False),
    ],
)
def test_installed_artifact_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    artifact: str,
    name: str,
    version: str,
    compiled: str,
    matches: bool,
) -> None:
    dist_info = tmp_path / "atune-1.2.3.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    extension = ModuleType("atune")
    monkeypatch.setattr(extension, "__version__", compiled, raising=False)
    monkeypatch.setitem(sys.modules, "atune", extension)
    script = ROOT / ".github/release/check_installed_wheel_identity.py"
    monkeypatch.setattr(sys, "argv", [str(script), artifact])
    if matches:
        runpy.run_path(str(script), run_name="__main__")
        assert (
            capsys.readouterr().out.strip()
            == f"{artifact} matches installed atune 1.2.3"
        )
    else:
        with pytest.raises(SystemExit) as error:
            runpy.run_path(str(script), run_name="__main__")
        assert str(error.value) == (
            f"{artifact} disagrees with installed metadata {name} {version} "
            f"and extension {compiled}"
        )
