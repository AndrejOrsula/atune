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
import tempfile
from contextlib import redirect_stdout

import pytest

HERE = pathlib.Path(__file__).parent

# The examples, discovered rather than listed, so a new file is covered the
# moment it lands. `parity.toml`'s exhaustiveness rule is what makes sure a new
# file is also *classified*; this only makes sure it runs.
EXAMPLES = sorted(
    path.name for path in HERE.glob("*.py") if path.name != pathlib.Path(__file__).name
)
CPU_TRAINING_EXAMPLES = frozenset(
    {"cleanrl_loop.py", "lightning_callback.py", "sb3_callback.py"}
)


def test_examples_were_discovered() -> None:
    """Guards against a glob that silently matches nothing.

    A parametrised test over an empty list is a green test that ran nothing —
    exactly a gate that cannot go red.
    """
    assert EXAMPLES, f"no examples found under {HERE}"
    assert CPU_TRAINING_EXAMPLES <= set(EXAMPLES), "a CPU training example is missing"


@pytest.mark.parametrize(
    "name",
    EXAMPLES,
    ids=lambda name: (
        f"cpu_training_example-{name}" if name in CPU_TRAINING_EXAMPLES else name
    ),
)
def test_example_runs(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs each example, capturing its output, and requires it to clean up.

    Output is captured rather than printed so a failure's traceback is not buried
    under a few hundred lines of trial summaries; on failure the captured text is
    attached to the assertion.

    The example gets a private temporary directory and must leave none of its
    own ``atune-*`` files there: a journal is a head file plus a ``.d/`` extent
    directory, and an example that deletes only the head leaves the rest behind
    on every run. Libraries' own scratch (Stable-Baselines3's default
    logger folders, lazily created caches) is theirs and is not checked.
    """
    path = HERE / name
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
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
    left = sorted(
        entry.name for entry in scratch.iterdir() if entry.name.startswith("atune-")
    )
    assert not left, f"{name} left {left} in its temporary directory"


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


def _resume_check() -> dict[str, object]:
    """``resume.py``'s module namespace, loaded without running its study."""
    return runpy.run_path(str(HERE / "resume.py"), run_name="resume_check")


def _trial(number: int, value: float | None, **params: object) -> object:
    """The three fields ``require_identical`` reads from a ``FrozenTrial``."""
    from types import SimpleNamespace

    return SimpleNamespace(number=number, value=value, params=params)


def test_resume_check_accepts_the_same_answer() -> None:
    """The comparison passes on bit-identical trials, NaN-free floats or not."""
    check = _resume_check()["require_identical"]
    check(_trial(3, 0.5, x=1.5, kind="a"), _trial(3, 0.5, x=1.5, kind="a"))


@pytest.mark.parametrize(
    ("resumed", "control", "message"),
    [
        (_trial(3, 0.5, x=1.5), _trial(4, 0.5, x=1.5), "best is #3"),
        (_trial(3, 0.0, x=1.5), _trial(3, -0.0, x=1.5), "best values differ"),
        (_trial(3, 0.5, x=1.5), _trial(3, 0.5, y=1.5), "has no `x`"),
        (
            _trial(3, 0.5, x=1.0),
            _trial(3, 0.5, x=1.0000000000000002),
            "parameter `x` differs",
        ),
        (_trial(3, None, x=1.5), _trial(3, 0.5, x=1.5), "has no objective value"),
    ],
)
def test_resume_check_refuses_a_divergent_answer(
    resumed: object, control: object, message: str
) -> None:
    """Each way a resumed study can disagree with its control is reported.

    The example's own run only ever takes the agreeing path, so without this
    the check could stop checking and every gate would stay green.
    """
    check = _resume_check()["require_identical"]
    with pytest.raises(AssertionError, match=message):
        check(resumed, control)
