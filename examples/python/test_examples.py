"""Runs every Python example, so none of them can rot silently.

The Python examples used to appear in no workflow and no test: they are the
first thing a ``pip install atune`` user reads, and nothing checked that they
still ran. This module is the gate — ``pytest examples/python`` after ``maturin
develop``.

Each example is imported and its ``main()`` called, rather than run as a
subprocess, for two reasons: an import failure names the offending line, and a
``SystemExit`` from a stray ``sys.exit`` would otherwise be invisible.

The parity **comparison** is not done here. That is ``cargo dev check-parity``,
which runs both languages' arms and compares their blocks; this file only
guarantees the Python arm runs at all.
"""

from __future__ import annotations

import importlib
import io
import pathlib
import runpy
import sys
from contextlib import redirect_stdout

import pytest

HERE = pathlib.Path(__file__).parent

# The examples, discovered rather than listed, so a new file is covered the
# moment it lands. `parity.toml`'s exhaustiveness rule is what makes sure a new
# file is also *classified*; this only makes sure it runs.
EXAMPLES = sorted(
    path.name for path in HERE.glob("*.py") if path.name != pathlib.Path(__file__).name
)


def test_examples_were_discovered() -> None:
    """Guards against a glob that silently matches nothing.

    A parametrised test over an empty list is a green test that ran nothing —
    exactly a gate that cannot go red.
    """
    assert EXAMPLES, f"no examples found under {HERE}"


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_runs(name: str) -> None:
    """Runs one example, capturing its output.

    Output is captured rather than printed so a failure's traceback is not buried
    under a few hundred lines of trial summaries; on failure the captured text is
    attached to the assertion.
    """
    path = HERE / name
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer):
            runpy.run_path(str(path), run_name="__main__")
    except Exception as error:  # noqa: BLE001 - the example failing IS the failure
        printed = buffer.getvalue()
        tail = "\n".join(printed.splitlines()[-10:])
        pytest.fail(f"{name} raised {error!r}\nlast output:\n{tail}")

    printed = buffer.getvalue()
    assert (
        printed.strip()
    ), f"{name} printed nothing; an example with no output is not a guide"


def test_atune_is_the_built_module() -> None:
    """Fails clearly when the wheel is missing, rather than obscurely later.

    Without ``maturin develop`` the examples fail on ``import atune`` with a
    ``ModuleNotFoundError`` that says nothing about what to do.
    """
    try:
        module = importlib.import_module("atune")
    except ModuleNotFoundError:  # pragma: no cover - only hit on a broken setup
        pytest.fail(
            "`atune` is not importable. Build it into the active environment first:\n"
            "    maturin develop -m crates/atune_py/Cargo.toml"
        )
    assert hasattr(module, "create_study")
    # The submodules must be importable, not merely reachable as attributes:
    # `import atune.samplers` used to raise while `atune.samplers.Tpe` worked.
    assert importlib.import_module("atune.samplers") is sys.modules["atune.samplers"]
    assert (
        importlib.import_module("atune.schedulers") is sys.modules["atune.schedulers"]
    )
