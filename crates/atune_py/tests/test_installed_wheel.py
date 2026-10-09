"""Installed-wheel regressions for Python run and queue ownership.

The Rust tests exercise the same cases through an embedded interpreter. These
tests add the artifact boundary: each case starts a clean subprocess with the
active test interpreter, outside the checkout, and refuses source-tree
shadowing before driving the public Python API.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

_SUBPROCESS_TIMEOUT_SECONDS = 30
_INSTALLED_WHEEL_PREFLIGHT = """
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


def _test_python() -> str:
    """Select the interpreter whose site-packages contain the wheel."""

    return os.environ.get("ATUNE_TEST_PYTHON", sys.executable)


def _run_installed(
    script: str,
    tmp_path: Path,
    *,
    timeout_seconds: int = _SUBPROCESS_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run one public-API scenario in an isolated installed-wheel process."""

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    try:
        completed = subprocess.run(
            [
                _test_python(),
                "-I",
                "-c",
                _INSTALLED_WHEEL_PREFLIGHT + textwrap.dedent(script),
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"installed-wheel subprocess exceeded {timeout_seconds}s: {error}")

    assert completed.returncode == 0, (
        f"installed-wheel subprocess failed with exit {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        pytest.fail(
            f"installed-wheel subprocess did not emit JSON: {error}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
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
import sys
import sysconfig

import atune

gil_disabled = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
is_cpython = sys.implementation.name == "cpython"
is_pinned_normal = (
    is_cpython and sys.version_info[:3] == (3, 10, 12) and not gil_disabled
)
is_pinned_free = (
    is_cpython
    and sys.version_info[:3] == (3, 14, 0)
    and sys.version_info.releaselevel == "candidate"
    and sys.version_info.serial == 3
    and gil_disabled
)
needs_safe_point = not is_pinned_normal
runtime = {"version": sys.version, "gil_disabled": gil_disabled}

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
if is_pinned_normal:
    assert state["nested"] is not None, "nested Trial operation was not observed"
    assert state["nested"]["kind"] == "atune_error", state["nested"]
    assert state["nested"]["message"] == (
        "this trial is already in use on this thread: a Trial method was "
        "re-entered from inside another one (usually a `__del__` run by the "
        "garbage collector during a Trial call). Move the work out of the "
        "finalizer, or call `gc.disable()` around the objective."
    )
    observed_timing = "during_parked_frame"
elif is_pinned_free:
    assert state["nested"] == {"kind": "success"}, state["nested"]
    observed_timing = "post_getter_safe_point"
else:
    assert state["nested"] is not None, "nested Trial operation was not observed"
    assert (
        state["nested"]["kind"] == "success"
        or (
            state["nested"]["kind"] == "atune_error"
            and "already in use on this thread" in state["nested"]["message"]
        )
    ), state["nested"]
    observed_timing = (
        "observed_reentrant_error"
        if state["nested"]["kind"] == "atune_error"
        else "observed_post_getter_success"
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
    )
    assert result["callback_fired"] is True
    assert "no longer active" in result["expired"]
    assert result["states"] == ["failed"]


def test_installed_wheel_unreachable_cycle_gc_observes_runtime_timing_and_terminalizes(
    tmp_path: Path,
) -> None:
    result = _run_installed(
        r"""
import gc
import json
from pathlib import Path
import sys
import sysconfig

import atune

gil_disabled = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
is_cpython = sys.implementation.name == "cpython"
is_pinned_normal = (
    is_cpython and sys.version_info[:3] == (3, 10, 12) and not gil_disabled
)
is_pinned_free = (
    is_cpython
    and sys.version_info[:3] == (3, 14, 0)
    and sys.version_info.releaselevel == "candidate"
    and sys.version_info.serial == 3
    and gil_disabled
)
needs_safe_point = not is_pinned_normal
runtime = {"version": sys.version, "gil_disabled": gil_disabled}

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
if is_pinned_normal:
    assert finalizer_nested["kind"] == "atune_error", finalizer_nested
    assert finalizer_nested["message"] == (
        "this trial is already in use on this thread: a Trial method was "
        "re-entered from inside another one (usually a `__del__` run by the "
        "garbage collector during a Trial call). Move the work out of the "
        "finalizer, or call `gc.disable()` around the objective."
    )
    assert finalizer_nested["window_armed"] is True
    observed_timing = "during_parked_frame"
elif is_pinned_free:
    assert finalizer_nested["kind"] == "success", finalizer_nested
    assert finalizer_nested["window_armed"] is True
    observed_timing = "post_getter_safe_point"
else:
    assert (
        finalizer_nested["kind"] == "success"
        or (
            finalizer_nested["kind"] == "atune_error"
            and "already in use on this thread" in finalizer_nested["message"]
        )
    ), finalizer_nested
    observed_timing = (
        "observed_reentrant_error"
        if finalizer_nested["kind"] == "atune_error"
        else "observed_post_getter_success"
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
    )
    assert result["cycle_collected"] is True
    assert "no longer active" in result["expired"]
    assert result["states"] == ["failed"]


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
