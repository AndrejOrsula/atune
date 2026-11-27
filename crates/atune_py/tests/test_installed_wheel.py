"""Installed-wheel regressions for Python run and queue ownership.

The Rust tests exercise the same cases through an embedded interpreter. These
tests add the artifact boundary: each case starts a clean subprocess with the
active test interpreter, outside the checkout, and refuses source-tree
shadowing before driving the public Python API.
"""

from __future__ import annotations

import json
import os
import selectors
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

_SUBPROCESS_TIMEOUT_SECONDS = 30
# A scenario past its deadline gets SIGABRT, on which faulthandler prints every
# thread's Python stack, so a hang names the call it is blocked in.
_DEADLINE_DUMP_GRACE_SECONDS = 10
_INSTALLED_WHEEL_PREFLIGHT = """
import faulthandler as _wheel_faulthandler
_wheel_faulthandler.enable(all_threads=True)
import sys as _wheel_sys
import sysconfig as _wheel_sysconfig
import atune as _atune_wheel
from pathlib import Path as _WheelPath

if _wheel_sysconfig.get_config_var("Py_GIL_DISABLED"):
    assert not _wheel_sys._is_gil_enabled(), (
        "atune import enabled the GIL in the free-threaded safety runtime"
    )

_wheel_package = _WheelPath(_atune_wheel.__file__).resolve()
for _ancestor in _wheel_package.parents:
    if (_ancestor / "crates" / "atune_py" / "Cargo.toml").is_file():
        _source_package = _ancestor / "crates" / "atune_py" / "python" / "atune"
        if _source_package in _wheel_package.parents:
            raise AssertionError(
                f"atune resolved from the source checkout: {_wheel_package}"
            )
"""


_GC_RUNTIME_PREFLIGHT = """
def _wheel_gc_runtime():
    gil_disabled = bool(_wheel_sysconfig.get_config_var("Py_GIL_DISABLED"))
    is_cpython = _wheel_sys.implementation.name == "cpython"
    pinned_normal = (
        is_cpython and _wheel_sys.version_info[:3] == (3, 10, 22) and not gil_disabled
    )
    pinned_free = (
        is_cpython
        and _wheel_sys.version_info[:3] == (3, 14, 0)
        and _wheel_sys.version_info.releaselevel == "candidate"
        and _wheel_sys.version_info.serial == 3
        and gil_disabled
    )
    runtime = {"version": _wheel_sys.version, "gil_disabled": gil_disabled}
    return runtime, pinned_normal, pinned_free


def _wheel_assert_gc_timing(
    observation, *, is_pinned_normal, is_pinned_free, require_armed=False
):
    assert observation is not None, "nested Trial operation was not observed"
    if require_armed:
        assert observation["window_armed"] is True
    if is_pinned_normal:
        assert observation["kind"] == "atune_error", observation
        assert observation["message"] == (
            "this trial is already in use on this thread: a Trial method was "
            "re-entered from inside another one (usually a `__del__` run by the "
            "garbage collector during a Trial call). Move the work out of the "
            "finalizer, or call `gc.disable()` around the objective."
        )
        return "during_parked_frame"
    if is_pinned_free:
        assert observation["kind"] == "success", observation
        return "post_getter_safe_point"

    assert observation["kind"] == "success" or (
        observation["kind"] == "atune_error"
        and "already in use on this thread" in observation["message"]
    ), observation
    return (
        "observed_reentrant_error"
        if observation["kind"] == "atune_error"
        else "observed_post_getter_success"
    )
"""


def _test_python() -> str:
    """Select the interpreter whose site-packages contain the wheel."""

    return os.environ.get("ATUNE_TEST_PYTHON", sys.executable)


def _thread_dump_at_deadline(process: subprocess.Popen[str]) -> tuple[str, str]:
    """Stop a scenario past its deadline and collect its output.

    SIGABRT makes the preflight's faulthandler write every thread's stack to
    stderr before the process dies; SIGKILL follows if it does not exit. A
    descendant still holding the pipes leaves the output unavailable rather
    than blocking the test run.
    """

    for stop in (lambda: process.send_signal(signal.SIGABRT), process.kill):
        stop()
        try:
            return process.communicate(timeout=_DEADLINE_DUMP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            continue
    return "", "(output unavailable: a descendant kept the pipes open)"


def _run_installed(
    script: str,
    tmp_path: Path,
    *,
    timeout_seconds: int = _SUBPROCESS_TIMEOUT_SECONDS,
    extra_preflight: str = "",
) -> dict[str, Any]:
    """Run one public-API scenario in an isolated installed-wheel process."""

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    process = subprocess.Popen(
        [
            _test_python(),
            "-I",
            "-c",
            _INSTALLED_WHEEL_PREFLIGHT + extra_preflight + textwrap.dedent(script),
        ],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        stdout, stderr = _thread_dump_at_deadline(process)
        pytest.fail(
            f"installed-wheel subprocess exceeded {timeout_seconds}s; "
            "its threads at the deadline are in stderr\n"
            f"stdout:\n{stdout}\n"
            f"stderr:\n{stderr}"
        )

    assert process.returncode == 0, (
        f"installed-wheel subprocess failed with exit {process.returncode}\n"
        f"stdout:\n{stdout}\n"
        f"stderr:\n{stderr}"
    )
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError as error:
        pytest.fail(
            f"installed-wheel subprocess did not emit JSON: {error}\n"
            f"stdout:\n{stdout}\n"
            f"stderr:\n{stderr}"
        )
    assert isinstance(result, dict), f"subprocess result is not an object: {result!r}"
    return result


def test_installed_wheel_fifo_covers_objective_and_callback_enqueue(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import json
from pathlib import Path

import atune
import atune.samplers
import atune.schedulers

package = Path(atune.__file__).resolve()

study = atune.create_study(direction="minimize", seed=0)
seen = []
study.enqueue({"x": 0.11})

def objective(trial):
    value = trial.suggest_float("x", 0.0, 1.0)
    seen.append((trial.number, value))
    if trial.number == 0:
        study.enqueue({"x": 0.22})
    return value

def callback(current, trial):
    if trial.number == 0:
        current.enqueue({"x": 0.33})

study.optimize(objective, n_trials=3, callbacks=[callback])
print(json.dumps({"package": str(package), "seen": seen}))
""",
        tmp_path,
    )
    assert result["seen"] == [[0, 0.11], [1, 0.22], [2, 0.33]]
    assert Path(result["package"]).is_file()


def test_installed_wheel_retains_fifo_after_stop_failure_and_manual_tell(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import json

import atune

study = atune.create_study(direction="minimize", seed=0)
seen = []
study.enqueue({"x": 0.11})
study.enqueue({"x": 0.22})

def stopping(trial):
    value = trial.suggest_float("x", 0.0, 1.0)
    seen.append(value)
    study.stop()
    return value

study.optimize(stopping, n_trials=10)

def normal(trial):
    value = trial.suggest_float("x", 0.0, 1.0)
    seen.append(value)
    return value

study.optimize(normal, n_trials=1)
study.enqueue({"x": 0.33})
study.enqueue({"x": 0.44})

def failing(trial):
    value = trial.suggest_float("x", 0.0, 1.0)
    seen.append(value)
    raise ValueError("expected failure")

try:
    study.optimize(failing, n_trials=1)
except ValueError:
    pass

study.optimize(normal, n_trials=1)
study.enqueue({"x": 0.55})
trial = study.ask()
manual_value = trial.suggest_float("x", 0.0, 1.0)
study.tell(trial, manual_value)
print(json.dumps({"seen": seen, "manual": manual_value, "count": len(study.trials)}))
""",
        tmp_path,
    )
    assert result == {
        "count": 5,
        "manual": 0.55,
        "seen": [0.11, 0.22, 0.33, 0.44],
    }


def test_installed_wheel_nested_optimize_preserves_stop_scope_and_releases_guard(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import json

import atune

study = atune.create_study(direction="minimize", seed=0)
outer = []
inner = []
nested_error = ""
ask_error = ""
tell_error = ""
reevaluate_error = ""
other = atune.create_study(direction="minimize", seed=1)
other_trial = other.ask()
other_trial.suggest_float("x", 0.0, 1.0)

def inner_objective(trial):
    inner.append(trial.number)
    return trial.suggest_float("x", 0.0, 1.0)

def outer_objective(trial):
    global ask_error, nested_error, reevaluate_error, tell_error
    outer.append(trial.number)
    if len(outer) == 1:
        study.stop()
        try:
            study.optimize(inner_objective, n_trials=1)
        except atune.AtuneError as error:
            nested_error = str(error)
        try:
            study.ask()
        except atune.AtuneError as error:
            ask_error = str(error)
        try:
            study.tell(other_trial, 0.5)
        except atune.AtuneError as error:
            tell_error = str(error)
        try:
            study.reevaluate(inner_objective, top_k=1)
        except atune.AtuneError as error:
            reevaluate_error = str(error)
    return trial.suggest_float("x", 0.0, 1.0)

study.optimize(outer_objective, n_trials=3)
after_outer = len(study.trials)
study.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=1)
after_followup = len(study.trials)
print(json.dumps({
    "outer": outer,
    "inner": inner,
    "nested_error": nested_error,
    "ask_error": ask_error,
    "tell_error": tell_error,
    "reevaluate_error": reevaluate_error,
    "after_outer": after_outer,
    "after_followup": after_followup,
}))
""",
        tmp_path,
    )
    assert result["outer"] == [0]
    assert result["inner"] == []
    assert "already running" in result["nested_error"]
    assert "already running" in result["ask_error"]
    assert "already running" in result["tell_error"]
    assert "already running" in result["reevaluate_error"]
    assert result["after_outer"] == 1
    assert result["after_followup"] == 2


def test_installed_wheel_drop_finalizes_parked_trial_and_allows_continuation(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import gc
import json

import atune

study = atune.create_study(direction="minimize", seed=0)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)
del trial
gc.collect()

next_trial = study.ask()
next_trial.suggest_float("x", 0.0, 1.0)
study.tell(next_trial, 0.25)
print(json.dumps({"states": [trial.state for trial in study.trials]}))
""",
        tmp_path,
    )
    assert result["states"] == ["failed", "complete"]


def test_installed_wheel_gc_callback_close_observes_runtime_timing_and_terminalizes(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import gc
import json
from pathlib import Path

import atune

runtime, is_pinned_normal, is_pinned_free = _wheel_gc_runtime()
needs_safe_point = not is_pinned_normal

storage = str((Path.cwd() / "gc-callback.db").resolve())
study = atune.create_study(direction="minimize", seed=7, storage=storage)
trial = study.ask()
assert trial is not None
trial.suggest_float("x", -1.0, 1.0)

original_threshold = gc.get_threshold()
was_enabled = gc.isenabled()
gc.disable()
slots = [None] * 4096
gc.collect(2)
state = {
    "armed": False,
    "fired": False,
    "nested": None,
    "callback_errors": [],
}
holder = [study]
del study

def python_noop():
    return None

def on_gc(phase, info):
    if phase == "start" and state["armed"] and not state["fired"]:
        state["fired"] = True
        try:
            trial.suggest_float("nested_reentry_probe", -1.0, 1.0)
        except atune.AtuneError as error:
            state["nested"] = {"kind": "atune_error", "message": str(error)}
        except BaseException as error:
            state["callback_errors"].append(
                f"nested {type(error).__name__}: {error}"
            )
        else:
            state["nested"] = {"kind": "success"}
        try:
            holder.clear()
        except BaseException as error:
            state["callback_errors"].append(
                f"owner clear {type(error).__name__}: {error}"
            )

gc.callbacks.append(on_gc)
expired = None
try:
    gc.enable()
    for index in range(len(slots)):
        gc.set_threshold(1, 1 if is_pinned_normal else 0, 1)
        state["armed"] = True
        try:
            slots[index] = trial.params
            if needs_safe_point:
                # Free-threaded CPython services pending GC at a bytecode safe
                # point after the Rust parked frame has returned.
                python_noop()
        except atune.AtuneError as error:
            expired = str(error)
            break
        finally:
            state["armed"] = False
            gc.set_threshold(1_000_000, 1_000_000, 1_000_000)
    if expired is None:
        try:
            trial.params
        except atune.AtuneError as error:
            expired = str(error)
finally:
    state["armed"] = False
    gc.callbacks.remove(on_gc)
    gc.set_threshold(*original_threshold)
    if was_enabled:
        gc.enable()
    else:
        gc.disable()

assert state["fired"], "GC callback did not run in the bounded Trial.params probe"
assert state["callback_errors"] == [], state["callback_errors"]
observed_timing = _wheel_assert_gc_timing(
    state["nested"],
    is_pinned_normal=is_pinned_normal,
    is_pinned_free=is_pinned_free,
)
assert expired is not None and "no longer active" in expired, expired
reopened = atune.load_study(storage)
assert [item.state for item in reopened.trials] == ["failed"]
print(json.dumps({
    "callback_fired": state["fired"],
    "nested": state["nested"],
    "observed_timing": observed_timing,
    "runtime": runtime,
    "expired": expired,
    "states": [item.state for item in reopened.trials],
}))
""",
        tmp_path,
        timeout_seconds=8,
        extra_preflight=_GC_RUNTIME_PREFLIGHT,
    )
    assert result["callback_fired"] is True
    assert "no longer active" in result["expired"]
    assert result["states"] == ["failed"]
    assert set(result["runtime"]) == {"version", "gil_disabled"}


def test_installed_wheel_unreachable_cycle_gc_observes_runtime_timing_and_terminalizes(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import gc
import json
from pathlib import Path

import atune

runtime, is_pinned_normal, is_pinned_free = _wheel_gc_runtime()
needs_safe_point = not is_pinned_normal

storage = str((Path.cwd() / "gc-cycle.db").resolve())
study = atune.create_study(direction="minimize", seed=7, storage=storage)
trial = study.ask()
assert trial is not None
trial.suggest_float("x", -1.0, 1.0)

original_threshold = gc.get_threshold()
was_enabled = gc.isenabled()
destroyed = []
callback_errors = []
finalizer_nested = None
state = {"armed": False}

def python_noop():
    return None

class CycleMarker:
    def __del__(self):
        global finalizer_nested
        try:
            trial.suggest_float("nested_finalizer_probe", -1.0, 1.0)
        except atune.AtuneError as error:
            finalizer_nested = {
                "kind": "atune_error",
                "message": str(error),
                "window_armed": state["armed"],
            }
        except BaseException as error:
            callback_errors.append(f"nested {type(error).__name__}: {error}")
        else:
            finalizer_nested = {
                "kind": "success",
                "window_armed": state["armed"],
            }
        destroyed.append("collected")

gc.disable()
slots = [None] * 4096
gc.collect(2)
unreachable = [study, CycleMarker()]
unreachable.append(unreachable)
del study, unreachable

expired = None
gc.enable()
try:
    for index in range(len(slots)):
        gc.set_threshold(1, 1 if is_pinned_normal else 0, 1)
        state["armed"] = True
        try:
            slots[index] = trial.params
            if needs_safe_point:
                # Process free-threaded pending GC after the getter returned.
                python_noop()
        except atune.AtuneError as error:
            expired = str(error)
            break
        finally:
            state["armed"] = False
            gc.set_threshold(1_000_000, 1_000_000, 1_000_000)
        if destroyed:
            try:
                trial.params
            except atune.AtuneError as error:
                expired = str(error)
                break
finally:
    state["armed"] = False
    gc.set_threshold(*original_threshold)
    if was_enabled:
        gc.enable()
    else:
        gc.disable()

assert destroyed == ["collected"], "unreachable cycle was not collected"
assert callback_errors == [], callback_errors
assert finalizer_nested is not None, "finalizer nested Trial operation was not observed"
observed_timing = _wheel_assert_gc_timing(
    finalizer_nested,
    is_pinned_normal=is_pinned_normal,
    is_pinned_free=is_pinned_free,
    require_armed=True,
)
assert expired is not None and "no longer active" in expired, expired
reopened = atune.load_study(storage)
assert [item.state for item in reopened.trials] == ["failed"]
print(json.dumps({
    "cycle_collected": bool(destroyed),
    "finalizer_nested": finalizer_nested,
    "observed_timing": observed_timing,
    "runtime": runtime,
    "expired": expired,
    "states": [item.state for item in reopened.trials],
}))
""",
        tmp_path,
        timeout_seconds=8,
        extra_preflight=_GC_RUNTIME_PREFLIGHT,
    )
    assert result["cycle_collected"] is True
    assert "no longer active" in result["expired"]
    assert result["states"] == ["failed"]
    assert set(result["runtime"]) == {"version", "gil_disabled"}


def test_installed_wheel_reachable_study_survives_repeated_params_and_tell(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import gc
import json
from pathlib import Path

import atune

storage = str((Path.cwd() / "gc-reachable.db").resolve())
study = atune.create_study(direction="minimize", seed=7, storage=storage)
trial = study.ask()
assert trial is not None
trial.suggest_float("x", -1.0, 1.0)
gc.disable()
slots = [None] * 1024
gc.collect(2)
try:
    gc.enable()
    for index in range(len(slots)):
        gc.set_threshold(1, 1, 1)
        slots[index] = trial.params
        gc.set_threshold(1_000_000, 1_000_000, 1_000_000)
finally:
    gc.set_threshold(700, 10, 10)
    gc.enable()
assert all(isinstance(item, dict) and item["x"] is not None for item in slots)
study.tell(trial, 1.0)
assert [item.state for item in study.trials] == ["complete"]
print(json.dumps({"retained": len(slots),
                  "states": [item.state for item in study.trials]}))
""",
        tmp_path,
        timeout_seconds=8,
    )
    assert result == {"retained": 1024, "states": ["complete"]}


def test_installed_wheel_releases_objective_and_callback_cycles_between_runs(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import gc
import json
import weakref

import atune

study = atune.create_study(direction="minimize", seed=0)
destroyed = []

class Objective:
    def __init__(self, tag):
        self.tag = tag
        self.study = None

    def __call__(self, trial):
        return trial.suggest_float("x", 0.0, 1.0)

    def __del__(self):
        destroyed.append(self.tag)

class Callback:
    def __init__(self, tag):
        self.tag = tag
        self.study = None

    def __call__(self, current, trial):
        return None

    def __del__(self):
        destroyed.append(self.tag)

def run_once(tag):
    objective = Objective(f"{tag}-objective")
    callback = Callback(f"{tag}-callback")
    # Deliberately make both callables own the Study. If the run machinery
    # retains either callable, this remains a live cycle while `study` lives.
    objective.study = study
    callback.study = study
    objective_ref = weakref.ref(objective)
    callback_ref = weakref.ref(callback)
    study.optimize(objective, n_trials=1, callbacks=[callback])
    del objective, callback
    gc.collect()
    return objective_ref() is None and callback_ref() is None

first_collected = run_once("first")
second_collected = run_once("second")
assert first_collected
assert second_collected
assert sorted(destroyed) == [
    "first-callback",
    "first-objective",
    "second-callback",
    "second-objective",
]
print(json.dumps({"destroyed": sorted(destroyed), "trials": len(study.trials)}))
""",
        tmp_path,
    )
    assert result == {
        "destroyed": [
            "first-callback",
            "first-objective",
            "second-callback",
            "second-objective",
        ],
        "trials": 2,
    }


def test_installed_wheel_callback_exception_releases_guard_and_retains_queue(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import json

import atune

study = atune.create_study(direction="minimize", seed=0)
seen = []
study.enqueue({"x": 0.11})
study.enqueue({"x": 0.22})

def objective(trial):
    value = trial.suggest_float("x", 0.0, 1.0)
    seen.append(value)
    return value

def callback(current, trial):
    assert trial.number == 0
    current.enqueue({"x": 0.33})
    raise RuntimeError("callback boom")

callback_error = None
try:
    study.optimize(objective, n_trials=1, callbacks=[callback])
except RuntimeError as error:
    callback_error = str(error)
assert callback_error == "callback boom"
assert seen == [0.11]

# The failed callback run released its active-run guard. The queued 0.22 and
# callback-enqueued 0.33 must still be consumed FIFO by later runs.
study.optimize(objective, n_trials=2)
study.enqueue({"x": 0.44})
study.optimize(objective, n_trials=1)
print(json.dumps({
    "callback_error": callback_error,
    "seen": seen,
    "states": [trial.state for trial in study.trials],
}))
""",
        tmp_path,
    )
    assert result == {
        "callback_error": "callback boom",
        "seen": [0.11, 0.22, 0.33, 0.44],
        "states": ["complete", "complete", "complete", "complete"],
    }


@pytest.mark.parametrize("backend", ["memory", "journal", "sqlite"])
def test_installed_wheel_named_constraints(tmp_path: Path, backend: str) -> None:
    storage = {
        "memory": ":memory:",
        "journal": str(tmp_path / "c.atj"),
        "sqlite": str(tmp_path / "c.db"),
    }[backend]
    result = _run_installed(
        r"""
import json, warnings
import atune

s = atune.create_study(storage=STORAGE, sampler=atune.samplers.Tpe(constraints=True), seed=11)
def objective(t):
    x = t.suggest_float("x", 0, 1)
    for key, value in [("b", -3), ("10", "2.5"), ("02", 1), ("2", -1), ("a", 0)]:
        t.set_constraint(key, value)
    view = t.constraints
    view["b"] = 100
    assert t.constraints["b"] == -3
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        t.set_constraint("b", 99)
        assert len(seen) == 1 and "already set" in str(seen[0].message)
    for bad in [float("nan"), float("inf"), -float("inf")]:
        try:
            t.set_constraint("bad", bad)
        except ValueError:
            pass
        else:
            raise AssertionError("nonfinite constraint accepted")
    return x
s.optimize(objective, n_trials=2)
expected = [1.0, -1.0, 2.5, 0.0, -3.0]
assert all(t.constraints == expected for t in s.trials)
assert s.user_attrs["atune_py.constraint_keys"] == ["02", "2", "10", "a", "b"]
if STORAGE != ":memory:":
    s = atune.load_study(STORAGE, sampler=atune.samplers.Tpe(constraints=True))
    assert s.trials[0].constraints == expected
    s.optimize(objective, n_trials=1)

def mismatch(t):
    t.set_constraint("different", 0)
    return 0
try:
    s.optimize(mismatch, n_trials=1)
except atune.AtuneError as error:
    assert "inconsistent constraint key set" in str(error)
else:
    raise AssertionError("schema mismatch accepted")
assert s.trials[-1].state == "failed"

manual = atune.create_study()
t = manual.ask()
t.set_constraint("limit", "-0.5")
manual.tell(t, 1)
assert manual.trials[0].constraints == [-0.5]
try:
    t.set_constraint("limit", 1)
except atune.AtuneError:
    pass
else:
    raise AssertionError("expired constraint write accepted")
print(json.dumps({"constraints": s.trials[0].constraints, "states": [t.state for t in s.trials]}))
""".replace("STORAGE", repr(storage)),
        tmp_path,
    )
    assert result["constraints"] == [1.0, -1.0, 2.5, 0.0, -3.0]
    assert result["states"][-1] == "failed"


def test_installed_wheel_constraint_aware_samplers(tmp_path: Path) -> None:
    result = _run_installed(
        r"""
import json
import atune

def run(aware):
    s = atune.create_study(sampler=atune.samplers.Tpe(constraints=aware), seed=11)
    def objective(t):
        x = t.suggest_float("x", 0, 1)
        t.set_constraint("lower_bound", 0.5 - x)
        return (x - 0.25) ** 2
    s.optimize(objective, n_trials=60)
    return sum(abs(t.params["x"] - 0.5) < 0.1 for t in s.trials[20:])
blind, aware = run(False), run(True)
assert aware >= 20 and blind <= 10, (blind, aware)

# First generation deliberately scores attractive infeasible candidates and
# one feasible candidate. Zero categorical mutation makes subsequent draws
# reveal feasibility-first survival without numeric interpolation.
d = {"x": {"kind": "categorical", "choices": ["feasible", "infeasible"]}}
s2 = atune.create_study(directions=["minimize", "minimize"], search_space=d, sampler=atune.samplers.Nsga2(population_size=4, mutation_prob=0), seed=13)
children = []
def objective(t):
    x = t.suggest_categorical("x", ["feasible", "infeasible"])
    children.append(x)
    t.set_constraint("limit", -1 if x == "feasible" else 1)
    return [10, 10] if x == "feasible" else [0, 0]
s2.optimize(objective, n_trials=12)
assert "feasible" in children[:4] and "infeasible" in children[:4], children
assert children[8:] == ["feasible"] * 4, children
assert all(t.params["x"] == "feasible" for t in s2.best_trials)
print(json.dumps({"blind": blind, "aware": aware, "children": children}))
""",
        tmp_path,
    )
    assert result["aware"] >= 20
    assert result["children"][8:] == ["feasible"] * 4


def test_installed_wheel_constraint_fan_and_reevaluation(tmp_path: Path) -> None:
    result = _run_installed(
        r"""
import json
import atune
s = atune.create_study(n_seeds=2, n_test_seeds=2, seed=4)
def objective(t):
    x = t.suggest_float("x", 0, 1)
    t.set_constraint("limit", -1 + 0.25 * t.replicate_index)
    return x
s.optimize(objective, n_trials=2)
before = [(t.values, t.constraints, t.user_attrs) for t in s.trials]
attrs_before = s.user_attrs
assert all(t.constraints == [-0.75] for t in s.trials)
s.reevaluate(objective, top_k=1)
assert before == [(t.values, t.constraints, t.user_attrs) for t in s.trials]
assert attrs_before == s.user_attrs
plain = atune.create_study(n_test_seeds=2, seed=4)
plain.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=1)
plain_before = plain.user_attrs
plain.reevaluate(objective, top_k=1)
assert plain.user_attrs == plain_before
assert plain.trials[0].constraints is None
print(json.dumps({"constraints": s.trials[0].constraints}))
""",
        tmp_path,
    )
    assert result["constraints"] == [-0.75]


def test_installed_wheel_directions_alias(tmp_path: Path) -> None:
    result = _run_installed(
        r"""
import json
import atune
for directions in ["maximize", ["minimize", "maximize"], ("minimize", "minimize")]:
    a = atune.create_study(direction=directions, seed=7)
    b = atune.create_study(directions=directions, seed=7)
    assert a.directions == b.directions
    f = lambda t: t.suggest_float("x", 0, 1) if isinstance(directions, str) else [t.suggest_float("x", 0, 1), 0]
    a.optimize(f, n_trials=3)
    b.optimize(f, n_trials=3)
    assert [(t.params, t.values) for t in a.trials] == [(t.params, t.values) for t in b.trials]
for kwargs in [{"direction": "minimize", "directions": ["minimize"]}, {"directions": []}]:
    try:
        atune.create_study(**kwargs)
    except atune.AtuneError:
        pass
    else:
        raise AssertionError("invalid directions accepted")
print(json.dumps({"checked": 3}))
""",
        tmp_path,
    )
    assert result["checked"] == 3


@pytest.mark.parametrize("real_optuna", [False, True])
def test_installed_wheel_optuna_pruned_lazy(tmp_path: Path, real_optuna: bool) -> None:
    if real_optuna:
        availability = _run_installed(
            """
import importlib.util
import json
print(json.dumps({"available": importlib.util.find_spec("optuna") is not None}))
""",
            tmp_path,
        )
        assert isinstance(availability.get("available"), bool), availability
        if not availability["available"]:
            pytest.skip(
                "real Optuna check requires Optuna in the installed-wheel interpreter"
            )
    result = _run_installed(
        r"""
import json, sys
import atune
assert "optuna" not in sys.modules
s = atune.create_study()
s.optimize(lambda t: 0, n_trials=1)
assert "optuna" not in sys.modules
OPTUNA_SETUP
class Child(optuna.TrialPruned):
    pass
def objective(t):
    t.report(3, 1)
    raise Child()
s.optimize(objective, n_trials=2)
assert [t.state for t in s.trials] == ["complete", "pruned", "pruned"]
assert s.trials[-1].value == 3
class TrialPruned(Exception):
    pass
try:
    s.optimize(lambda t: (_ for _ in ()).throw(TrialPruned()), n_trials=1)
except TrialPruned:
    pass
assert s.trials[-1].state == "failed"
print(json.dumps({"states": [t.state for t in s.trials]}))
""".replace(
            "OPTUNA_SETUP",
            (
                "import optuna; assert optuna.__version__ == '5.1.0'"
                if real_optuna
                else "import types; optuna = types.ModuleType('optuna'); optuna.TrialPruned = type('TrialPruned', (Exception,), {}); sys.modules['optuna'] = optuna"
            ),
        ),
        tmp_path,
    )
    assert result["states"] == ["complete", "pruned", "pruned", "failed"]


def test_installed_wheel_gp_carbs_auto(tmp_path: Path) -> None:
    result = _run_installed(
        r"""
import json, sys
import atune
space = {"x": {"kind": "float", "low": -1, "high": 1}}
def trajectory(factory, directions, objective):
    s = atune.create_study(directions=directions, search_space=space, sampler=factory(), seed=19)
    s.optimize(objective, n_trials=5)
    return [(t.params, t.values) for t in s.trials]
f = lambda t: t.suggest_float("x", -1, 1) ** 2
# The startup, candidate and refinement keywords drive the earlier search.
factories = [lambda: atune.samplers.GpEi(n_startup_trials=2, n_candidates=16, refinement_rounds=1, optuna_search=False), lambda: atune.samplers.Auto(space, n_trials=16)]
for factory in factories:
    assert trajectory(factory, ["minimize"], f) == trajectory(factory, ["minimize"], f)
assert trajectory(factories[0], ["minimize"], f)[2:] != trajectory(atune.samplers.Qmc, ["minimize"], f)[2:]
carbs = lambda: atune.samplers.Carbs(n_startup_trials=2, n_candidates=8)
def performance_cost(t):
    x = t.suggest_float("x", -1, 1)
    return [x*x, 2+x]
assert trajectory(carbs, ["minimize", "minimize"], performance_cost) == trajectory(carbs, ["minimize", "minimize"], performance_cost)
assert trajectory(carbs, ["minimize", "minimize"], performance_cost)[2:] != trajectory(atune.samplers.Qmc, ["minimize", "minimize"], performance_cost)[2:]
# Auto is the actual facade selector, not an alias: short budgets select Qmc.
assert trajectory(lambda: atune.samplers.Auto(space, n_trials=5), ["minimize"], f) == trajectory(atune.samplers.Qmc, ["minimize"], f)
# Grid and multiobjective routes have their own shape requirements.
grid_space = {"x": {"kind": "categorical", "choices": [1, 2]}}
s = atune.create_study(sampler=atune.samplers.Auto(grid_space, n_trials=2))
s.optimize(lambda t: float(t.suggest_categorical("x", [1, 2])), n_trials=2)
assert [t.params["x"] for t in s.trials] == [1, 2]
# Auto must refuse mismatched directions or explicit space at creation.
for kwargs in [{"directions": ["maximize"]}, {"search_space": {"x": {"kind": "float", "low": 0, "high": 1}}}]:
    try:
        atune.create_study(sampler=atune.samplers.Auto(space, n_trials=16), **kwargs)
    except atune.AtuneError:
        pass
    else:
        raise AssertionError("Auto inputs silently contradicted")
assert "numpy" not in sys.modules
stored = atune.create_study(storage="space.atj", search_space=space)
stored = atune.create_study(storage="space.atj", search_space=space, load_if_exists=True)
try:
    atune.create_study(storage="space.atj", search_space=grid_space, load_if_exists=True)
except atune.AtuneError:
    pass
else:
    raise AssertionError("stored declared space silently contradicted")
print(json.dumps({"factories": 3, "grid": [t.params["x"] for t in s.trials]}))
""",
        tmp_path,
        timeout_seconds=90,
    )
    assert result == {"factories": 3, "grid": [1, 2]}


@pytest.mark.parametrize("backend", ["memory", "journal", "sqlite"])
def test_installed_wheel_create_add_trials(tmp_path: Path, backend: str) -> None:
    storage = {
        "memory": ":memory:",
        "journal": str(tmp_path / "h.atj"),
        "sqlite": str(tmp_path / "h.db"),
    }[backend]
    result = _run_installed(
        r"""
import json
import atune
s = atune.create_study(storage=STORAGE, seed=7)
s.enqueue({"x": 0.25})
d = {"x": {"kind": "float", "low": 0, "high": 1}}
frozen = atune.create_trial(value=1.5, params={"x": 0.5}, distributions=d, intermediate_values={2: 2.0, 1: 3.0}, user_attrs={"source": ["prior", 1]}, constraints={"limit": -1})
assert frozen.number == -1 and frozen.value == 1.5
assert frozen.datetime_start.year > 1970
s.add_trial(frozen)
s.add_trials(iter([atune.create_trial(state=atune.TrialState.PRUNED, params={"x": 0.2}, distributions=d, intermediate_values={1: 4.0}), atune.create_trial(state="failed")]))
assert [t.number for t in s.trials] == [0, 1, 2]
assert [t.state for t in s.trials] == ["complete", "pruned", "failed"]
assert s.trials[0].user_attrs["source"] == ["prior", 1]
assert s.trials[0].constraints == [-1]
assert s.trials[0].distributions == frozen.distributions
assert s.trials[0].datetime_start is not None
assert s.trials[0].intermediate_values == {1: 3.0, 2: 2.0}
assert s.trials[1].value == 4
assert frozen.number == -1
if STORAGE != ":memory:":
    s = atune.load_study(STORAGE)
    assert s.trials[0].constraints == [-1]
# Reopen keeps queued configs on the original in-memory handle only. Test the
# queue before reopen in separate memory study to avoid conflating durability.
queued = atune.create_study()
queued.enqueue({"x": 0.25})
queued.add_trial(frozen)
queued.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=1)
assert queued.trials[1].params == {"x": 0.25}

copy = atune.create_study()
copy.add_trials(s.trials)
assert copy.trials[0].constraints == [-1]
assert copy.trials[0].user_attrs == s.trials[0].user_attrs
# Categorical payloads survive typed history as well.
cat = atune.create_trial(value=1, params={"kind": True, "units": 32}, distributions={"kind": {"kind": "bool"}, "units": {"kind": "categorical", "choices": [16, 32]}})
copy.add_trial(cat)
assert type(copy.trials[-1].params["kind"]) is bool
assert type(copy.trials[-1].params["units"]) is int

before = len(copy.trials)
try:
    copy.add_trial(atune.create_trial(values=[1, 2]))
except atune.AtuneError:
    pass
else:
    raise AssertionError("objective arity mismatch accepted")
assert len(copy.trials) == before
for kwargs in [{"value": 1, "values": [1]}, {"value": float("nan")}, {"state": "waiting"}, {"value": 1, "params": {"x": 2}, "distributions": d}, {"value": 1, "distributions": d}, {"state": "failed", "value": 1}]:
    try:
        atune.create_trial(**kwargs)
    except atune.AtuneError:
        pass
    else:
        raise AssertionError(f"invalid trial accepted: {kwargs}")
try:
    atune.create_trial(value=1, params={"": 0.5}, distributions={"": d["x"]})
except atune.AtuneError:
    pass
else:
    raise AssertionError("empty parameter name accepted")
batch = atune.create_study()
try:
    batch.add_trials([atune.create_trial(value=1), atune.create_trial(values=[1, 2])])
except atune.AtuneError:
    pass
else:
    raise AssertionError("invalid batch accepted")
assert len(batch.trials) == 1  # sequential, not atomic
live = batch.ask()
try:
    batch.add_trial(atune.create_trial(value=1))
except atune.AtuneError:
    pass
else:
    raise AssertionError("history mutation accepted with outstanding ask")
batch.tell(live, 1)
def guarded(t):
    try:
        batch.add_trials([atune.create_trial(value=1)])
    except atune.AtuneError:
        return 1
    raise AssertionError("history mutation accepted during optimize")
batch.optimize(guarded, n_trials=1)
assert len(batch.trials) == 3
print(json.dumps({"states": [t.state for t in s.trials], "copied": len(copy.trials)}))
""".replace("STORAGE", repr(storage)),
        tmp_path,
    )
    assert result == {"states": ["complete", "pruned", "failed"], "copied": 4}


def test_installed_wheel_max_trials_callback(tmp_path: Path) -> None:
    result = _run_installed(
        r"""
import json
import atune
s = atune.create_study()
s.add_trial(atune.create_trial(value=1))
s.add_trial(atune.create_trial(state="failed"))
def objective(t):
    if t.number == 2:
        raise atune.TrialPruned()
    return 0
s.optimize(objective, callbacks=[atune.MaxTrialsCallback(3)])
assert [t.state for t in s.trials] == ["complete", "failed", "pruned", "complete", "complete"]
s.optimize(lambda t: 0, callbacks=[atune.MaxTrialsCallback(6, states=None)])
assert len(s.trials) == 6
s.optimize(lambda t: (_ for _ in ()).throw(atune.Pruned()), callbacks=[atune.MaxTrialsCallback(2, states=[atune.TrialState.PRUNED])])
assert len(s.get_trials(states=["pruned"])) == 2
s.optimize(lambda t: 0, n_trials=2, callbacks=[atune.MaxTrialsCallback(0, states=[])])
# Zero threshold triggers even when the filtered count is zero, as Optuna does.
assert len(s.trials) == 8
try:
    atune.MaxTrialsCallback(2, states=["typo"])
except atune.AtuneError:
    pass
else:
    raise AssertionError("unknown callback state accepted")
print(json.dumps({"count": len(s.trials)}))
""",
        tmp_path,
    )
    assert result["count"] == 8


def test_installed_wheel_no_numpy_import(tmp_path: Path) -> None:
    result = _run_installed(
        r"""
import importlib.abc, sys, json
class NoNumpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" or fullname.startswith("numpy."):
            raise ModuleNotFoundError("numpy deliberately absent")
sys.meta_path.insert(0, NoNumpy())
import atune
s = atune.create_study()
s.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=3)
assert "numpy" not in sys.modules
try:
    s.trials_dataframe()
except atune.AtuneError as error:
    assert "requires numpy" in str(error) and "atune[dataframe]" in str(error)
else:
    raise AssertionError("dataframe export succeeded without NumPy")
print(json.dumps({"numpy_loaded": "numpy" in sys.modules, "count": len(s.trials)}))
""",
        tmp_path,
    )
    assert result == {"numpy_loaded": False, "count": 3}


def test_installed_wheel_population_submodule_and_snapshots(tmp_path: Path) -> None:
    result = _run_installed(
        r"""
import json
from pathlib import Path
import atune
import atune.pb2
from atune.pb2 import InRunPopulation, Ipbt

assert InRunPopulation is atune.pb2.InRunPopulation
assert Ipbt is atune.pb2.Ipbt
assert (Path(atune.__file__).parent / 'pb2.pyi').is_file()
space = {'x': {'kind': 'float', 'low': 0.0, 'high': 1.0}}
p = InRunPopulation(space, 4, ready_reports=1, explore='perturb', seed=9)
for member in range(p.members):
    p.report(member, 0.0, float(member))
exploits = p.decide()
assert exploits and p.params(exploits[0]['recipient']) == exploits[0]['params']
resumed = InRunPopulation(space, 4, ready_reports=1, explore='perturb', seed=9)
resumed.restore(p.snapshot())
assert p.snapshot() == resumed.snapshot()
q = Ipbt(space, 4, 4.0, 1.0, seed=9)
interval = q.round()
for slot in interval['slots']:
    q.report_start(slot, float(slot))
    q.report(slot, float(slot))
actions = q.decide()
assert any(action['kind'] == 'retire' for action in actions)
resumed_q = Ipbt(space, 4, 4.0, 1.0, seed=9)
resumed_q.restore(q.snapshot())
assert q.snapshot() == resumed_q.snapshot()
print(json.dumps({'kinds': [json.loads(p.snapshot())['kind'], json.loads(q.snapshot())['kind']]}))
""",
        tmp_path,
    )
    assert result["kinds"] == ["atune.inrun_population", "atune.ipbt"]


def test_installed_wheel_other_threads_are_refused_while_the_owner_runs_ask_tell(
    tmp_path: Path,
) -> None:
    # Live study and trial operations belong to the creating thread. These
    # intruder threads hammer every storage-touching operation while the owner
    # runs journal-backed ask/tell rounds and reads, so another thread is ready
    # to reach the same handles between the owner's calls and while one of its
    # reads waits on storage with the GIL released. Each must be refused
    # before it touches any state, and the owner's records must come out
    # exactly as told.
    result = _run_installed(
        r"""
import json
import threading
import time

import atune

ROUNDS = 8
INTRUDERS = 3

study = atune.create_study(direction="minimize", storage="study.atj", seed=0)
live = {"trial": None}
stop = threading.Event()
ready = threading.Barrier(INTRUDERS + 1)
guard = threading.Lock()
refusals = {}
unexpected = []
rounds = [0] * INTRUDERS


def operations():
    trial = live["trial"]
    yield "ask", study.ask
    yield "trials", lambda: study.trials
    yield "best_trial", lambda: study.best_trial
    yield "best_value", lambda: study.best_value
    yield "best_trials", lambda: study.best_trials
    yield "get_trials", lambda: study.get_trials(states=["complete"])
    yield "user_attrs", lambda: study.user_attrs
    yield "set_user_attr", lambda: study.set_user_attr("intruder", 1)
    yield "enqueue", lambda: study.enqueue({"x": 0.5})
    yield "resource_ledger", study.resource_ledger
    yield "lineage", study.lineage
    yield "stop", study.stop
    if trial is not None:
        yield "tell", lambda: study.tell(trial, -1.0)
        yield "trial.number", lambda: trial.number
        yield "trial.suggest_float", lambda: trial.suggest_float("y", 0.0, 1.0)


def intruder(index):
    while True:
        for name, operation in operations():
            try:
                operation()
            except atune.AtuneError as error:
                with guard:
                    if "belongs to another thread" in str(error):
                        refusals[name] = refusals.get(name, 0) + 1
                    else:
                        unexpected.append(f"{name}: {error}")
            except BaseException as error:
                with guard:
                    unexpected.append(f"{name}: {error!r}")
            else:
                with guard:
                    unexpected.append(f"{name} succeeded off its owner thread")
        rounds[index] += 1
        if rounds[index] == 1:
            ready.wait()
        if stop.is_set():
            return


threads = [threading.Thread(target=intruder, args=(index,)) for index in range(INTRUDERS)]
for thread in threads:
    thread.start()
ready.wait()
for round_index in range(ROUNDS):
    trial = study.ask()
    trial.suggest_float("x", 0.0, 1.0)
    live["trial"] = trial
    if round_index == 0:
        # Two more rounds per intruder guarantee one that started after the
        # trial became visible, so every trial operation is tried too.
        seen = list(rounds)
        while any(rounds[index] < seen[index] + 2 for index in range(INTRUDERS)):
            time.sleep(0.001)
    assert len(study.trials) == round_index + 1
    assert study.best_value == (None if round_index == 0 else 0.0)
    study.tell(trial, float(round_index))
live["trial"] = None
stop.set()
for thread in threads:
    thread.join()
trials = study.trials
print(json.dumps({
    "unexpected": unexpected,
    "refused": sorted(refusals),
    "numbers": [trial.number for trial in trials],
    "states": [trial.state for trial in trials],
    "values": [trial.value for trial in trials],
    "best_value": study.best_value,
    "user_attrs": study.user_attrs,
}))
""",
        tmp_path,
        timeout_seconds=120,
    )
    assert result["unexpected"] == []
    assert result["refused"] == sorted(
        [
            "ask",
            "best_trial",
            "best_trials",
            "best_value",
            "enqueue",
            "get_trials",
            "lineage",
            "resource_ledger",
            "set_user_attr",
            "stop",
            "tell",
            "trial.number",
            "trial.suggest_float",
            "trials",
            "user_attrs",
        ]
    )
    assert result["numbers"] == list(range(8))
    assert result["states"] == ["complete"] * 8
    assert result["values"] == [float(index) for index in range(8)]
    assert result["best_value"] == 0.0
    assert result["user_attrs"] == {}


def test_installed_wheel_thread_owned_handles_share_one_journal(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
from contextlib import nullcontext
import json
import sysconfig
import threading
import time

import atune

WORKERS = 4
ROUNDS = 5
PATH = "shared.atj"
free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
atune.create_study(direction="minimize", storage=PATH, name="shared", seed=0)
load_lock = threading.Lock()
start = threading.Barrier(WORKERS)
errors = [None] * WORKERS
lost_ask = [False] * WORKERS
work = [[] for _ in range(WORKERS)]


def live_owner(error):
    return type(error) is atune.AtuneError and str(error) in {
        "backpressure: study finalization ownership changed during recovery grace",
        "backpressure: study finalization ownership changed during recovery acquisition",
    }


def lost_lease(error):
    return type(error) is atune.RetryableError and str(error) == "trial lease lost"


def ask(study):
    deadline = time.monotonic() + 10
    while True:
        try:
            return study.ask()
        except atune.AtuneError as error:
            # A confirmed live owner blocked this ask before it reserved work.
            if not free_threaded or not live_owner(error) or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def worker(index):
    try:
        with load_lock if free_threaded else nullcontext():
            study = atune.load_study(PATH, name="shared")
            # Reserve one trial per free-threaded handle before their concurrent tells.
            first_trial = study.ask() if free_threaded else None
        start.wait(timeout=60)
        for round_index in range(ROUNDS):
            try:
                trial = first_trial if first_trial is not None else ask(study)
                first_trial = None
            except atune.RetryableError as error:
                if not free_threaded or not lost_lease(error):
                    raise
                lost_ask[index] = True
                return
            number = trial.number
            trial.suggest_float("x", 0.0, 1.0)
            value = float(index * 100 + round_index)
            try:
                study.tell(trial, value)
            except atune.AtuneError as error:
                if not free_threaded or not (live_owner(error) or lost_lease(error)):
                    raise
                # The terminal write may have committed. Verify it at readback.
            assert study.best_trial is not None
            assert len(study.trials) >= round_index + 1
            complete = {(t.number, t.value) for t in study.get_trials(states=["complete"])}
            assert (number, value) in complete, (number, value, complete)
            assert isinstance(study.user_attrs, dict)
            work[index].append((number, value))
        study.set_user_attr(f"worker_{index}", index)
    except BaseException as error:
        errors[index] = repr(error)
        start.abort()


threads = [threading.Thread(target=worker, args=(i,)) for i in range(WORKERS)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
final = atune.load_study(PATH, name="shared")
print(json.dumps({
    "free_threaded": free_threaded, "errors": errors, "lost_ask": lost_ask,
    "work": work, "attrs": final.user_attrs, "best": final.best_value,
    "trials": sorted((t.number, t.value, t.state) for t in final.trials),
}))
""",
        tmp_path,
        timeout_seconds=120,
    )
    assert result["errors"] == [None] * 4, result
    expected = sorted(pair for worker in result["work"] for pair in worker)
    assert result["trials"] == [
        [number, value, "complete"] for number, value in expected
    ]
    assert [number for number, _ in expected] == list(range(len(expected)))
    finished = {}
    for index, worker in enumerate(result["work"]):
        if result["lost_ask"][index]:
            assert result["free_threaded"] and 0 < len(worker) < 5, result
        else:
            assert len(worker) == 5, result
            finished[f"worker_{index}"] = index
        assert [value for _, value in worker] == [
            index * 100 + i for i in range(len(worker))
        ]
    assert finished and result["attrs"] == finished
    assert result["best"] == min(value for _, value in expected)


def test_installed_wheel_storage_wait_lets_other_threads_run(tmp_path: Path) -> None:
    # A plain file where the journal's lease directory belongs is a legacy
    # lock, which atune never reclaims: every journal write polls it until it
    # is gone. Here only a heartbeat thread removes it, after it has ticked,
    # so `set_user_attr`, a journal write, can return only if it let that
    # thread run. With a one-minute switch interval and no blocking call
    # between arming the heartbeat and the write, nothing else hands it the
    # GIL. A call that holds the GIL stalls until the faulthandler watchdog
    # dumps every thread's stack and exits.
    result = _run_installed(
        r"""
import faulthandler
import json
import os
import sys
import threading
import time
from pathlib import Path

import atune

TICKS = 20

faulthandler.dump_traceback_later(30, exit=True)
journal = Path("study.atj").resolve()
study = atune.create_study(direction="minimize", storage=str(journal), seed=0)
lock = Path(str(journal) + ".lock")
os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
state = {"ticks": 0, "ticks_in_call": 0, "returned": False}
armed = threading.Event()


def heartbeat():
    armed.wait()
    while state["ticks"] < TICKS:
        state["ticks"] += 1
        if not state["returned"]:
            state["ticks_in_call"] += 1
        time.sleep(0.001)
    lock.unlink()


sys.setswitchinterval(60.0)
thread = threading.Thread(target=heartbeat)
thread.start()
armed.set()
study.set_user_attr("probe", 1)
state["returned"] = True
ticks_at_return = state["ticks"]
thread.join()
sys.setswitchinterval(0.005)
faulthandler.cancel_dump_traceback_later()
print(json.dumps({
    "ticks_at_return": ticks_at_return,
    "ticks_in_call": state["ticks_in_call"],
    "user_attrs": study.user_attrs,
}))
""",
        tmp_path,
        timeout_seconds=90,
    )
    assert result["ticks_at_return"] == 20
    assert result["ticks_in_call"] == 20
    assert result["user_attrs"] == {"probe": 1}


def test_installed_wheel_trial_storage_waits_let_other_threads_run(
    tmp_path: Path,
) -> None:
    # The `Trial` side of the probe above: `suggest_float` on a new
    # parameter, `report` and `set_user_attr` are journal writes, so each one
    # polls the planted legacy lock and can return only if it let the
    # heartbeat thread run. A call that keeps the GIL stops every thread of
    # the process; a separate process then removes the lock after 10 s, the
    # call returns with no heartbeat tick inside it, and the assertion names
    # it. The faulthandler watchdog stays as the last bound.
    result = _run_installed(
        r"""
import faulthandler
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import atune

TICKS = 20
UNLOCK_LATER = (
    "import pathlib, sys, time; time.sleep(10); "
    "pathlib.Path(sys.argv[1]).unlink(missing_ok=True)"
)

faulthandler.dump_traceback_later(60, exit=True)
journal = Path("study.atj").resolve()
study = atune.create_study(direction="minimize", storage=str(journal), seed=0)
trial = study.ask()
lock = Path(str(journal) + ".lock")
ticks_in_call = {}


def through_the_lock(name, call):
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    outside = subprocess.Popen(
        [sys.executable, "-I", "-c", UNLOCK_LATER, str(lock)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    state = {"ticks": 0, "ticks_in_call": 0, "returned": False}
    armed = threading.Event()

    def heartbeat():
        armed.wait()
        while state["ticks"] < TICKS:
            state["ticks"] += 1
            if not state["returned"]:
                state["ticks_in_call"] += 1
            time.sleep(0.001)
        lock.unlink(missing_ok=True)

    sys.setswitchinterval(60.0)
    thread = threading.Thread(target=heartbeat)
    thread.start()
    armed.set()
    call()
    state["returned"] = True
    thread.join()
    sys.setswitchinterval(0.005)
    outside.kill()
    outside.wait()
    ticks_in_call[name] = state["ticks_in_call"]


through_the_lock("suggest_float", lambda: trial.suggest_float("x", 0.0, 1.0))
through_the_lock("report", lambda: trial.report(0.5, 1))
through_the_lock("set_user_attr", lambda: trial.set_user_attr("probe", 1))
study.tell(trial, 1.0)
faulthandler.cancel_dump_traceback_later()
finished = study.trials[0]
print(json.dumps({
    "ticks_in_call": ticks_in_call,
    "params": sorted(finished.params),
    "intermediate_values": {str(k): v for k, v in finished.intermediate_values.items()},
    "user_attrs": finished.user_attrs,
}))
""",
        tmp_path,
        timeout_seconds=120,
    )
    assert result["ticks_in_call"] == {
        "suggest_float": 20,
        "report": 20,
        "set_user_attr": 20,
    }
    assert result["params"] == ["x"]
    assert result["intermediate_values"] == {"1": 0.5}
    assert result["user_attrs"] == {"probe": 1}


def test_installed_wheel_storage_open_lets_other_threads_run(tmp_path: Path) -> None:
    # The factory side of the probes above: `create_study` and
    # `load_study` open a `*.atj` journal under its lease, so each one polls
    # a planted legacy lock and can return only if it let the heartbeat
    # thread run. A factory that keeps the GIL stops every thread of the
    # process; a separate process then removes the lock after 5 s, the call
    # returns with no heartbeat tick inside it, and the assertion names it.
    result = _run_installed(
        r"""
import faulthandler
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import atune

TICKS = 20
UNLOCK_LATER = (
    "import pathlib, sys, time; time.sleep(5); "
    "pathlib.Path(sys.argv[1]).unlink(missing_ok=True)"
)

faulthandler.dump_traceback_later(60, exit=True)
journal = Path("study.atj").resolve()
fresh = Path("fresh.atj").resolve()
atune.create_study(direction="minimize", storage=str(journal), seed=0)
ticks_in_call = {}


def through_the_lock(name, path, call):
    lock = Path(str(path) + ".lock")
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    outside = subprocess.Popen(
        [sys.executable, "-I", "-c", UNLOCK_LATER, str(lock)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    state = {"ticks": 0, "ticks_in_call": 0, "returned": False}
    armed = threading.Event()

    def heartbeat():
        armed.wait()
        while state["ticks"] < TICKS:
            state["ticks"] += 1
            if not state["returned"]:
                state["ticks_in_call"] += 1
            time.sleep(0.001)
        lock.unlink(missing_ok=True)

    sys.setswitchinterval(60.0)
    thread = threading.Thread(target=heartbeat)
    thread.start()
    armed.set()
    study = call()
    state["returned"] = True
    thread.join()
    sys.setswitchinterval(0.005)
    outside.kill()
    outside.wait()
    ticks_in_call[name] = state["ticks_in_call"]
    return study


created = through_the_lock(
    "create_study",
    fresh,
    lambda: atune.create_study(direction="maximize", storage=str(fresh), seed=1),
)
loaded = through_the_lock("load_study", journal, lambda: atune.load_study(str(journal)))
reopened = through_the_lock(
    "create_study_load_if_exists",
    journal,
    lambda: atune.create_study(storage=str(journal), load_if_exists=True),
)
faulthandler.cancel_dump_traceback_later()
print(json.dumps({
    "ticks_in_call": ticks_in_call,
    "directions": [
        created.direction,
        loaded.direction,
        reopened.direction,
    ],
}))
""",
        tmp_path,
        timeout_seconds=120,
    )
    assert result["ticks_in_call"] == {
        "create_study": 20,
        "load_study": 20,
        "create_study_load_if_exists": 20,
    }
    assert result["directions"] == ["maximize", "minimize", "minimize"]


def test_installed_wheel_freeze_thaw_freezes_and_thaws_the_exact_sets(
    tmp_path: Path,
) -> None:
    """The Python twin of `atune_bench`'s `freeze_thaw_oracle` seam scenario.

    Same five curves, seed 7, twelve steps and `kappa=4.0`; the noise is the
    bench's own SplitMix64 wobble, recomputed here. The objective continues from
    `trial.parent_step`, so a thawed trial resumes rather than restarts.
    """

    result = _run_installed(
        r"""
import json
import math

import atune
import atune.schedulers

MASK = (1 << 64) - 1
SEED = 7
FINAL_STEP = 12


def splitmix64(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def noise_seed(number):
    return splitmix64(SEED ^ splitmix64(number + 1))


def unit_noise(seed, step):
    hashed = splitmix64(seed ^ splitmix64(step + 0x9E3779B9))
    return 2.0 * ((hashed >> 11) / float(1 << 53)) - 1.0


# (asymptote, rate, noise): mid, slow winner, deceptive, mid, deceptive.
CURVES = [
    (0.75, 2.0, 0.0),
    (0.98, 0.10, 0.15),
    (0.50, 2.0, 0.0),
    (0.75, 2.0, 0.0),
    (0.50, 2.0, 0.0),
]


def value_at(number, step):
    asymptote, rate, noise = CURVES[number]
    trend = asymptote * (1.0 - math.exp(-rate * step))
    if noise == 0.0:
        return trend
    return noise * unit_noise(noise_seed(number), step) + trend


calls = []
pauses = []


def objective(trial):
    number = trial.number
    start = trial.parent_step
    calls.append([number, start])
    for step in range((start or 0) + 1, FINAL_STEP + 1):
        trial.record_checkpoint(step, f"ckpt/{number}/{step}")
        try:
            trial.report(value_at(number, step), step)
        except atune.Paused:
            pauses.append([number, step])
            raise
    return value_at(number, FINAL_STEP)


scheduler = atune.schedulers.FreezeThaw(1, kappa=4.0)
study = atune.create_study(direction="maximize", scheduler=scheduler, seed=SEED)
study.optimize(objective, n_trials=len(CURVES))

try:
    atune.schedulers.FreezeThaw(0)
except atune.AtuneError as error:
    zero_interval = type(error).__name__
else:
    zero_interval = None

trials = sorted(study.trials, key=lambda trial: trial.number)
best = study.best_trial
print(json.dumps({
    "repr": repr(scheduler),
    "calls": calls,
    "pauses": pauses,
    "states": [trial.state for trial in trials],
    "steps": [max(step for step, _ in trial.intermediates) for trial in trials],
    "values": [trial.value for trial in trials],
    "best": None if best is None else best.number,
    "zero_interval": zero_interval,
}))
""",
        tmp_path,
    )
    paused = sorted({number for number, _ in result["pauses"]})
    resumed = sorted({number for number, start in result["calls"] if start is not None})
    assert result["repr"] == "<atune.schedulers.Scheduler>"
    assert paused == [1, 2, 4], result
    assert resumed == [1], result
    assert result["states"] == ["complete", "complete", "paused", "complete", "paused"]
    winner_pause = max(step for number, step in result["pauses"] if number == 1)
    assert [1, winner_pause] in result["calls"], result
    assert result["steps"][1] == 12 > winner_pause
    assert result["best"] == 1
    assert result["values"][1] > result["values"][0]
    assert sum(result["steps"]) < 60, result
    assert result["zero_interval"] == "AtuneError"


def test_installed_wheel_diagnose_reports_the_doctor_findings(tmp_path: Path) -> None:
    """`Study.diagnose` returns `atune doctor --format json`'s object.

    Sixteen complete trials whose four best sit at `lr=99` of `[0, 100]` are
    the Rust `diagnose` boundary-pressure fixture; the journal round trip
    checks the result does not depend on the handle that wrote the trials.
    """

    result = _run_installed(
        r"""
import json

import atune

DIST = {"kind": "float", "low": 0.0, "high": 100.0}
path = "diagnose.atj"
study = atune.create_study(direction="minimize", storage=path, seed=0)
too_few = study.diagnose()
study.add_trials(
    atune.create_trial(
        value=float(i),
        params={"lr": 99.0 if i < 4 else 50.0},
        distributions={"lr": DIST},
    )
    for i in range(16)
)
plain = study.diagnose()
tpe = study.diagnose(sampler="tpe")
del study
reloaded = atune.load_study(path).diagnose()
try:
    atune.create_study().diagnose(sampler="Tpe")
except atune.AtuneError as error:
    unknown = type(error).__name__
else:
    unknown = None
print(json.dumps({
    "too_few": too_few,
    "plain": plain,
    "tpe": tpe,
    "reloaded": reloaded,
    "unknown": unknown,
}))
""",
        tmp_path,
    )
    assert result["too_few"] == {
        "completed": 0,
        "insufficient_data": True,
        "findings": [],
    }
    inert = {
        "kind": "Inert",
        "reason": "needs at least 32 completed trials (16 so far)",
    }
    no_sampler = "needs the study's configured sampler, which was not given"
    plain = result["plain"]
    assert plain == {
        "completed": 16,
        "insufficient_data": False,
        "findings": [
            {
                "parameter": "lr",
                "message": "lr's upper bound (uniform(0, 100)) is crowded: 100% of "
                "the top 4 trial(s) sit in the outer band, including the best trial",
                "fix": {
                    "description": "widen lr's upper bound and re-run \u2014 the "
                    "suggested range roughly doubles the span on that side",
                    "param_line": "lr=uniform(0, 200)",
                },
                "rule": {"kind": "BoundaryPressure", "side": "High", "pressure": 1.0},
            }
        ],
        "unchecked": [
            inert,
            {"kind": "SamplerMismatch", "reason": no_sampler},
            {"kind": "BudgetStarved", "reason": no_sampler},
        ],
    }
    tpe = result["tpe"]
    assert tpe["findings"][0] == plain["findings"][0]
    assert [finding["rule"] for finding in tpe["findings"][1:]] == [
        {"kind": "SamplerMismatch", "configured": "Tpe", "suggested": "GpEi"}
    ]
    assert tpe["unchecked"] == [inert]
    assert result["reloaded"] == plain
    assert result["unknown"] == "AtuneError"


def _serve_cli() -> str:
    """The `atune` CLI binary that serves a study (``ATUNE_TEST_CLI``)."""

    cli = os.environ.get("ATUNE_TEST_CLI")
    if not cli:
        pytest.skip("set ATUNE_TEST_CLI to a built `atune` binary for `atune serve`")
    return cli


def test_installed_wheel_runs_a_study_on_a_remote_server(tmp_path: Path) -> None:
    """A Python study on `atune://` storage, served by a real `atune serve`.

    The server owns the journal; Python writes only through the wire. After the
    server stops, the journal holds exactly the trials Python saw.
    """

    served = tmp_path / "served.atj"
    server = subprocess.Popen(
        [
            _serve_cli(),
            "serve",
            "--storage",
            str(served),
            "--bind",
            "127.0.0.1:0",
        ],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert server.stdout is not None
        selector = selectors.DefaultSelector()
        selector.register(server.stdout, selectors.EVENT_READ)
        ready = selector.select(timeout=_SUBPROCESS_TIMEOUT_SECONDS)
        selector.close()
        banner = server.stdout.readline() if ready else ""
        assert (
            "listening on " in banner
        ), f"atune serve did not start: {banner!r} {server.poll()}"
        address = banner.split("listening on ", 1)[1].split()[0]
        remote = _run_installed(
            f"""
import json
import atune

SPEC = "atune://{address}"
study = atune.create_study(storage=SPEC, name="remote", seed=3)
study.optimize(lambda t: t.suggest_float("x", -1.0, 1.0) ** 2, n_trials=4)
trial = study.ask()
x = trial.suggest_float("x", -1.0, 1.0)
study.tell(trial, x * x)
del study
again = atune.load_study(SPEC, name="remote")
again.optimize(lambda t: t.suggest_float("x", -1.0, 1.0) ** 2, n_trials=1)
try:
    atune.create_study(storage=SPEC, name="second")
except atune.AtuneError as error:
    second = type(error).__name__
else:
    second = None
print(json.dumps({{
    "trials": [[t.number, t.state, t.params, t.values] for t in again.trials],
    "best": again.best_trial.number,
    "second": second,
}}))
""",
            tmp_path,
        )
    finally:
        server.kill()
        server.wait(timeout=_SUBPROCESS_TIMEOUT_SECONDS)
    assert server.returncode is not None

    stored = _run_installed(
        f"""
import json
import atune

study = atune.load_study({str(served)!r})
print(json.dumps({{
    "name": study.name,
    "trials": [[t.number, t.state, t.params, t.values] for t in study.trials],
}}))
""",
        tmp_path,
    )
    assert len(remote["trials"]) == 6
    assert [trial[1] for trial in remote["trials"]] == ["complete"] * 6
    assert remote["second"] == "AtuneError"
    assert stored == {"name": "remote", "trials": remote["trials"]}
