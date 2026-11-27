#!/usr/bin/env python3
"""Bounded installed-wheel lifecycle and retention probe.

This file is an executable test seam, not a production runtime helper.  Invoke
it with the interpreter that owns the wheel under test and with a temporary
working directory, for example::

    python lifecycle.py --cycles 3 --warmup 2 --output /tmp/lifecycle.json

The process imports :mod:`atune` itself, validates that the import did not come
from this checkout, and then creates and drops a fresh study for every fixed
workload case on every cycle.  The normal process allocator is measured with
``tracemalloc`` and CPython allocated-block counts; RSS is retained only as
context.  A sanitizer runtime can run this same file and keep its unsuppressed
diagnostic stream separate from the JSON evidence.

The top-level ``passed`` field is scoped by ``acceptance_scope``: it includes
ownership and traced-growth checks for the default observer, and ownership
checks only when the unprofiled sanitizer observer is selected.  Native handle
release always remains a separate sanitizer check.

``--atune-free-control`` is the sanitizer run's same-process-shape control: it
imports NumPy through the probe's own call chain, holds the NumPy capsule
references rust-numpy holds, and exits without importing atune.  Its leak
report is what ``check_python_safety.py --control-log`` compares the probe's
report with.  Give the probe ``--no-atune-free-control`` and otherwise the same
arguments: CPython's free lists recycle objects, so the allocation stack a leak
report shows for an object depends on every allocation before it, and both
processes must parse the same arguments before NumPy is imported.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import re
import sys
import sysconfig
import tempfile
import time
import tracemalloc
import weakref
from pathlib import Path
from typing import Any, Callable

SCHEMA = 1
PROBE_NAME = "atune.python.lifecycle"
TRIALS_PER_CASE = 4
MAX_CYCLES = 64
MAX_WARMUP = 16
MIN_MEASURED_CYCLES = 2
# rust-numpy 0.30 (`get_numpy_api` in `npyffi/mod.rs`) takes one reference to
# each NumPy C-API capsule it uses and never releases it, so the capsule
# outlives interpreter finalization.  atune uses the array API only.
RUST_NUMPY_PINNED_CAPSULES = (("numpy._core.multiarray", "_ARRAY_API"),)

# This is a reviewed fixed bound for the lifecycle workload.  It is deliberately
# independent of observed snapshots and is not scaled by the process RSS or by
# the number of cycles.  Native allocations are covered by the separate
# runtime/sanitizer evidence; tracemalloc cannot see them.
TRACEMALLOC_GROWTH_LIMIT_BYTES = 64 * 1024
ALLOCATED_BLOCK_GROWTH_LIMIT = 2048
GROWTH_CONTROL_BYTES_PER_CYCLE = 128 * 1024
ALLOCATOR_LABELS = ("default", "pymalloc", "malloc", "sanitizer")
MEMORY_OBSERVERS = ("tracemalloc", "none")
NATIVE_SANITIZER_GATE = "native_sanitizer"
TRACED_GROWTH_GATE = "traced_growth_normal_and_malloc"
# GCC's `libasan`, and Clang's runtime under either layout: the per-arch name
# (`lib/linux/libclang_rt.asan-x86_64.so`) or the per-target directory's
# (`lib/x86_64-unknown-linux-gnu/libclang_rt.asan.so`, LLVM's release builds).
_ASAN_RUNTIME_NAME = re.compile(
    r"(?:libasan\.so(?:\.[0-9]+(?:\.[0-9]+)*)?|"
    r"libclang_rt\.asan(?:-[^/]+)?\.so(?:\.[0-9]+(?:\.[0-9]+)*)?)$"
)

CASE_NAMES = (
    "success",
    "objective_failure",
    "unhandled_objective_failure",
    "callback_failure",
    "stop",
    "abandoned_trial",
    "queue_ownership",
    "n_jobs_concurrency",
    "numpy_exports",
)

# Deliberate negative control.  It is never populated by a normal run.  The
# control keeps a study and its callable graph alive after a cycle, so the
# weak-reference check must fail even on an allocator that does not expose native
# retention through tracemalloc.
_NEGATIVE_HOLD: list[object] = []
_GROWTH_HOLD: list[bytes] = []


class ProbeError(RuntimeError):
    """A fail-closed probe setup or workload error."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class _Sentinel:
    """Weak-referenceable object owned by one objective or callback."""

    def __init__(self, label: str) -> None:
        self.label = label


class _TrackedObjective:
    """Objective object that makes callback/Study ownership observable."""

    def __init__(
        self,
        study: Any,
        sentinel: _Sentinel,
        values: list[float] | None = None,
        mode: str = "success",
        error_type: type[BaseException] = RuntimeError,
    ) -> None:
        self.study = study
        self.sentinel = sentinel
        self.values = values
        self.mode = mode
        self.error_type = error_type

    def __call__(self, trial: Any) -> Any:
        value = float(trial.suggest_float("x", 0.0, 1.0))
        if self.values is not None:
            self.values.append(value)
        if self.mode == "failure":
            raise self.error_type("lifecycle objective failure")
        if self.mode == "stop":
            self.study.stop()
        if self.mode == "multiobjective":
            return [value, 1.0 - value]
        return value


class _TrackedCallback:
    """Callback object that owns the Study for a release check."""

    def __init__(
        self,
        study: Any,
        sentinel: _Sentinel,
        mode: str = "success",
    ) -> None:
        self.study = study
        self.sentinel = sentinel
        self.mode = mode

    def __call__(self, study: Any, trial: Any) -> None:
        del study, trial
        if self.mode == "failure":
            raise RuntimeError("lifecycle callback failure")


def _acceptance_contract(memory_observer: str) -> dict[str, Any]:
    """Describe exactly what the top-level ``passed`` result covers."""

    if memory_observer == "none":
        return {
            "acceptance_scope": "ownership_only",
            "required_separate_gates": [
                NATIVE_SANITIZER_GATE,
                TRACED_GROWTH_GATE,
            ],
            "acceptance_note": (
                "passed=true means ownership and garbage checks passed; traced "
                "growth was intentionally unavailable, so normal/malloc traced "
                "growth and native handle release require separate gates"
            ),
        }
    return {
        "acceptance_scope": "ownership_and_traced_growth",
        "required_separate_gates": [NATIVE_SANITIZER_GATE],
        "acceptance_note": (
            "passed=true means ownership checks and the fixed traced-growth "
            "bound passed; native handle release still requires the separate "
            "sanitizer gate"
        ),
    }


def _positive_count(value: str) -> int:
    """Parse a bounded positive command-line count."""

    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("count must be an integer") from error
    if count <= 0:
        raise argparse.ArgumentTypeError("count must be positive")
    return count


def _bounded_count(value: str, upper: int, label: str) -> int:
    """Parse one count while preventing an unbounded probe workload."""

    count = _positive_count(value)
    if count > upper:
        raise argparse.ArgumentTypeError(f"{label} must be at most {upper}")
    return count


def _parser() -> argparse.ArgumentParser:
    """Build the small public CLI."""

    parser = argparse.ArgumentParser(description=__doc__)
    default_allocator = os.environ.get("ATUNE_ALLOCATOR", "default")
    parser.add_argument(
        "--cycles",
        type=lambda value: _bounded_count(value, MAX_CYCLES, "cycles"),
        default=3,
        help="measured fixed-work cycles (at most 64; default: 3)",
    )
    parser.add_argument(
        "--warmup",
        type=lambda value: _bounded_count(value, MAX_WARMUP, "warmup"),
        default=2,
        help="warmup cycles discarded from growth deltas (at most 16; default: 2)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON evidence path, normally outside the checkout",
    )
    parser.add_argument(
        "--allocator",
        default=default_allocator,
        choices=ALLOCATOR_LABELS,
        help=(
            "allocator/runtime label for evidence (default, pymalloc, malloc, "
            "or sanitizer)"
        ),
    )
    parser.add_argument(
        "--memory-observer",
        default="tracemalloc",
        choices=MEMORY_OBSERVERS,
        help=(
            "retained-memory observer; none is restricted to a proven ASan "
            "without-pymalloc runtime (default: tracemalloc)"
        ),
    )
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument(
        "--negative-control",
        action="store_true",
        help="retain one completed object graph; expected to fail with exit 1",
    )
    controls.add_argument(
        "--negative-growth-control",
        action="store_true",
        help=(
            "retain 128 KiB of Python byte buffers per cycle without the watched "
            "object graph; expected to fail memory growth"
        ),
    )
    controls.add_argument(
        "--atune-free-control",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "import NumPy as the probe does, hold rust-numpy's capsule "
            "references, and exit without importing atune; give the probe it "
            "is compared with --no-atune-free-control"
        ),
    )
    if default_allocator not in ALLOCATOR_LABELS:
        parser.error(
            "environment ATUNE_ALLOCATOR: invalid choice: "
            f"{default_allocator!r} (choose from {', '.join(ALLOCATOR_LABELS)})"
        )
    return parser


def _interpreter_info() -> dict[str, Any]:
    """Return reproducibility identity for the active interpreter."""

    config = sysconfig.get_config_vars()
    gil_disabled = config.get("Py_GIL_DISABLED")
    return {
        "executable": str(Path(sys.executable).resolve()),
        "implementation": platform.python_implementation(),
        "version": platform.python_version(),
        "version_string": sys.version,
        "prefix": str(Path(sys.prefix).resolve()),
        "base_prefix": str(Path(sys.base_prefix).resolve()),
        "cache_tag": getattr(sys.implementation, "cache_tag", None),
        "soabi": config.get("SOABI"),
        "ignore_environment": bool(getattr(sys.flags, "ignore_environment", False)),
        "isolated": bool(getattr(sys.flags, "isolated", False)),
        "gil_disabled": bool(gil_disabled) if gil_disabled is not None else None,
    }


def _asan_runtime_paths_from_maps(maps: str) -> list[str]:
    """Extract unique real ASan runtime paths from Linux procfs map text."""

    paths: set[str] = set()
    for line in maps.splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        path = " ".join(fields[5:])
        if path.endswith(" (deleted)"):
            path = path[: -len(" (deleted)")]
        if _ASAN_RUNTIME_NAME.fullmatch(Path(path).name):
            paths.add(path)
    return sorted(paths)


def _asan_runtime_paths() -> list[str] | None:
    """Read unique real ASan runtime paths from the live process map."""

    try:
        maps = Path("/proc/self/maps").read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return None
    return _asan_runtime_paths_from_maps(maps)


def _asan_runtime_loaded(paths: list[str] | None = None) -> bool | None:
    """Require exactly one mapped ASan runtime, rejecting absent/multiple ones."""

    if paths is None:
        paths = _asan_runtime_paths()
    if paths is None:
        return None
    return len(paths) == 1


def _allocator_info(requested: str) -> dict[str, Any]:
    """Return actual allocator facts without trusting an ignored environment."""

    config = sysconfig.get_config_vars()
    config_args = str(config.get("CONFIG_ARGS") or "")
    compile_flags = " ".join(
        str(config.get(name) or "")
        for name in ("CFLAGS", "PY_CFLAGS", "PY_CORE_CFLAGS")
    )
    link_flags = " ".join(
        str(config.get(name) or "") for name in ("LDFLAGS", "PY_LDFLAGS")
    )
    asan_markers = (
        "-fsanitize=address",
        "--with-address-sanitizer",
        "libasan",
        "libclang_rt.asan",
    )
    asan_configured = any(
        marker in f"{config_args} {compile_flags} {link_flags}".lower()
        for marker in asan_markers
    )
    pymalloc = config.get("WITH_PYMALLOC")
    if pymalloc is not None:
        pymalloc = bool(pymalloc)
    without_pymalloc_configured = (
        "--without-pymalloc" in config_args.lower() or pymalloc is False
    )
    asan_runtime_paths = _asan_runtime_paths()
    get_blocks: Callable[[], int] | None = getattr(sys, "getallocatedblocks", None)
    allocated_blocks = get_blocks() if get_blocks is not None else None
    runtime_pymalloc = (
        allocated_blocks > 0 if allocated_blocks is not None else pymalloc
    )
    return {
        "requested": requested,
        "pythonmalloc_environment": os.environ.get("PYTHONMALLOC"),
        "pymalloc": pymalloc,
        "runtime_pymalloc": runtime_pymalloc,
        "with_pymalloc": config.get("WITH_PYMALLOC"),
        "asan_configured": asan_configured,
        "asan_runtime_loaded": _asan_runtime_loaded(asan_runtime_paths),
        "asan_runtime_paths": asan_runtime_paths,
        "asan_runtime_count": (
            len(asan_runtime_paths) if asan_runtime_paths is not None else None
        ),
        "without_pymalloc_configured": without_pymalloc_configured,
        "config_args": config_args,
        "tracemalloc_frames": 25,
    }


def _validate_allocator_request(allocator: dict[str, Any]) -> None:
    """Reject a contradictory explicit allocator claim."""

    requested = str(allocator["requested"]).lower()
    if requested not in ALLOCATOR_LABELS:
        raise ProbeError("allocator_identity", f"unknown allocator label: {requested}")
    pythonmalloc = allocator.get("pythonmalloc_environment")
    if requested == "default" and pythonmalloc:
        normalized = str(pythonmalloc).strip().lower()
        if normalized not in {"", "default"}:
            raise ProbeError(
                "allocator_identity",
                "effective PYTHONMALLOC requires an explicit allocator label; "
                f"requested={requested!r}, PYTHONMALLOC={pythonmalloc!r}",
            )
    actual = allocator["runtime_pymalloc"]
    if requested in {"malloc", "without-pymalloc", "no-pymalloc"}:
        if actual is True:
            raise ProbeError(
                "allocator_identity",
                "requested a malloc/no-pymalloc runtime but runtime_pymalloc is true",
            )
    elif requested == "pymalloc" and actual is False:
        raise ProbeError(
            "allocator_identity",
            "requested a pymalloc runtime but runtime_pymalloc is false",
        )


def _validate_memory_observer(
    args: argparse.Namespace,
    allocator: dict[str, Any],
) -> None:
    """Require hard runtime evidence before disabling traced-memory observation."""

    observer = str(args.memory_observer).lower()
    if observer not in MEMORY_OBSERVERS:
        raise ProbeError("memory_observer", f"unknown memory observer: {observer}")
    if observer == "tracemalloc":
        return
    if args.negative_growth_control:
        raise ProbeError(
            "memory_observer",
            "--negative-growth-control requires --memory-observer tracemalloc",
        )
    proven_asan_without_pymalloc = (
        allocator["requested"] == "sanitizer"
        and allocator["asan_configured"] is True
        and allocator["asan_runtime_loaded"] is True
        and allocator["without_pymalloc_configured"] is True
        and allocator["pymalloc"] is False
        and allocator["runtime_pymalloc"] is False
    )
    if not proven_asan_without_pymalloc:
        raise ProbeError(
            "memory_observer",
            "--memory-observer none requires --allocator sanitizer plus "
            "ASan runtime evidence and a configured/runtime-confirmed "
            "without-pymalloc interpreter",
        )


def _source_package_paths() -> tuple[Path, ...]:
    """Return source-tree package paths that must never satisfy this probe."""

    try:
        checkout = Path(__file__).resolve().parents[4]
    except IndexError:
        return ()
    source = checkout / "crates" / "atune_py" / "python" / "atune"
    return (source,)


def _installed_atune_identity(atune: Any) -> dict[str, Any]:
    """Prove that atune came from its installed distribution."""

    package_file_value = getattr(atune, "__file__", None)
    if not package_file_value:
        raise ProbeError("package_identity", "atune has no __file__")
    package_file = Path(str(package_file_value)).resolve()
    source_paths = _source_package_paths()
    shadowed = [
        str(source)
        for source in source_paths
        if package_file == source or source in package_file.parents
    ]
    if shadowed:
        raise ProbeError(
            "source_shadowing",
            f"atune resolved from the source checkout: {package_file}",
        )

    try:
        distribution = importlib.metadata.distribution("atune")
        distribution_version = distribution.version
    except importlib.metadata.PackageNotFoundError as error:
        raise ProbeError(
            "package_identity", "installed atune distribution is missing"
        ) from error
    distribution_root = Path(str(distribution.locate_file(""))).resolve()
    if (
        package_file != distribution_root
        and distribution_root not in package_file.parents
    ):
        raise ProbeError(
            "package_identity",
            "atune import is outside the selected installed distribution",
        )
    runtime_version = str(getattr(atune, "__version__", distribution_version))
    if runtime_version != str(distribution_version):
        raise ProbeError(
            "package_identity",
            f"atune runtime version {runtime_version!r} differs from distribution "
            f"{distribution_version!r}",
        )
    direct_url_text = distribution.read_text("direct_url.json")
    direct_url: dict[str, Any] | None = None
    if direct_url_text is not None:
        try:
            parsed_direct_url = json.loads(direct_url_text)
        except json.JSONDecodeError as error:
            raise ProbeError(
                "package_identity", "atune direct_url.json is malformed"
            ) from error
        if not isinstance(parsed_direct_url, dict):
            raise ProbeError(
                "package_identity", "atune direct_url.json is not an object"
            )
        direct_url = parsed_direct_url
    package = {
        "name": "atune",
        "version": runtime_version,
        "distribution_version": str(distribution_version),
        "distribution_location": str(distribution_root),
        "direct_url": direct_url,
        "origin": str(package_file),
        "installed": True,
        "source_shadow_paths": shadowed,
    }
    return package


def _load_installed_packages(
    include_atune: bool,
) -> tuple[Any, Any, dict[str, Any] | None, dict[str, Any]]:
    """Import atune/NumPy and prove both came from installed distributions.

    Without ``include_atune`` only NumPy is imported, from this same frame, so
    the atune-free control imports it through the probe's call chain.
    """

    try:
        import numpy

        atune = None
        if include_atune:
            import atune
    except Exception as error:  # pragma: no cover - depends on test runtime
        raise ProbeError(
            "import", f"installed wheel import failed: {error!r}"
        ) from error

    package = _installed_atune_identity(atune) if atune is not None else None
    try:
        numpy_distribution = importlib.metadata.distribution("numpy")
        numpy_distribution_version = str(numpy_distribution.version)
    except importlib.metadata.PackageNotFoundError as error:
        raise ProbeError(
            "numpy_identity", "installed NumPy distribution is missing"
        ) from error
    numpy_distribution_root = Path(str(numpy_distribution.locate_file(""))).resolve()
    numpy_file_value = getattr(numpy, "__file__", None)
    if not numpy_file_value:
        raise ProbeError("numpy_identity", "NumPy has no __file__")
    numpy_file = Path(str(numpy_file_value)).resolve()
    if (
        numpy_file != numpy_distribution_root
        and numpy_distribution_root not in numpy_file.parents
    ):
        raise ProbeError(
            "numpy_identity",
            "NumPy import is outside the selected installed distribution",
        )
    numpy_runtime_version = str(getattr(numpy, "__version__", "unknown"))
    if numpy_runtime_version != numpy_distribution_version:
        raise ProbeError(
            "numpy_identity",
            f"NumPy runtime version {numpy_runtime_version!r} differs from "
            f"distribution {numpy_distribution_version!r}",
        )
    numpy_info = {
        "name": "numpy",
        "version": numpy_runtime_version,
        "distribution_version": numpy_distribution_version,
        "distribution_location": str(numpy_distribution_root),
        "origin": str(numpy_file),
        "installed": True,
    }
    return atune, numpy, package, numpy_info


def _pin_rust_numpy_capsules() -> list[str]:
    """Hold the NumPy capsule references rust-numpy holds, without atune.

    Each listed capsule gets one reference that is never released, as
    rust-numpy's ``get_numpy_api`` takes, so this process's leak report
    carries the same capsule records as the probe's.  Nothing else is held.
    """

    import ctypes

    pinned: list[str] = []
    for module_name, attribute in RUST_NUMPY_PINNED_CAPSULES:
        capsule = getattr(importlib.import_module(module_name), attribute, None)
        if type(capsule).__name__ != "PyCapsule":
            raise ProbeError(
                "atune_free_control", f"{module_name}.{attribute} is not a capsule"
            )
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(capsule))
        pinned.append(f"{module_name}.{attribute}")
    return pinned


def _atune_modules() -> list[str]:
    """Return every imported atune module name."""

    return sorted(
        name for name in sys.modules if name == "atune" or name.startswith("atune.")
    )


def _watch(
    refs: dict[str, weakref.ReferenceType[Any]],
    unsupported: list[str],
    label: str,
    value: Any,
) -> None:
    """Register a weak reference, recording unsupported extension types."""

    try:
        refs[label] = weakref.ref(value)
    except TypeError:
        unsupported.append(label)


def _release(
    refs: dict[str, weakref.ReferenceType[Any]],
    unsupported: list[str],
    gc_garbage_before: int,
) -> dict[str, Any]:
    """Collect cycles and report every still-live watched object."""

    collected = 0
    for _ in range(3):
        collected += gc.collect()
    retained = sorted(
        label for label, reference in refs.items() if reference() is not None
    )
    gc_garbage_after = len(gc.garbage)
    new_gc_garbage = max(0, gc_garbage_after - gc_garbage_before)
    return {
        "weakref_supported": sorted(refs),
        "weakref_unsupported": sorted(unsupported),
        "weakrefs_collected": not retained,
        "retained_objects": retained,
        "gc_collected": collected,
        "gc_garbage_before": gc_garbage_before,
        "gc_garbage_after": gc_garbage_after,
        "new_gc_garbage": new_gc_garbage,
        "gc_garbage": gc_garbage_after,
    }


def _new_study(atune: Any) -> Any:
    """Create one independent in-memory Study for a workload case."""

    return atune.create_study(direction="minimize", seed=0)


def _execute_case(
    name: str,
    atune: Any,
    numpy: Any,
    negative_control: bool,
) -> tuple[dict[str, Any], dict[str, weakref.ReferenceType[Any]], list[str]]:
    """Run one public-API case and return checks plus release watches."""

    refs: dict[str, weakref.ReferenceType[Any]] = {}
    unsupported: list[str] = []
    checks: dict[str, Any] = {}

    if name == "success":
        study = _new_study(atune)
        sentinel = _Sentinel("success")
        values: list[float] = []
        objective = _TrackedObjective(study, sentinel, values)
        callback = _TrackedCallback(study, _Sentinel("success-callback"))
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "objective", objective)
        _watch(refs, unsupported, "callback", callback)
        _watch(refs, unsupported, "objective_sentinel", sentinel)
        _watch(refs, unsupported, "callback_sentinel", callback.sentinel)
        study.optimize(objective, n_trials=TRIALS_PER_CASE, callbacks=[callback])
        states = [trial.state for trial in study.trials]
        if states != ["complete"] * TRIALS_PER_CASE:
            raise ProbeError("case", f"success states were {states!r}")
        checks.update({"trial_count": len(states), "values": values})
        if negative_control:
            _NEGATIVE_HOLD.extend(
                (study, objective, callback, sentinel, callback.sentinel)
            )
        return checks, refs, unsupported

    if name == "objective_failure":
        study = _new_study(atune)
        sentinel = _Sentinel("objective-failure")
        objective = _TrackedObjective(study, sentinel, mode="failure")
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "objective", objective)
        _watch(refs, unsupported, "objective_sentinel", sentinel)
        study.optimize(objective, n_trials=TRIALS_PER_CASE, catch=(RuntimeError,))
        states = [trial.state for trial in study.trials]
        if states != ["failed"] * TRIALS_PER_CASE:
            raise ProbeError("case", f"objective failure states were {states!r}")
        checks.update({"trial_count": len(states), "failure_caught": True})
        return checks, refs, unsupported

    if name == "unhandled_objective_failure":
        study = _new_study(atune)
        sentinel = _Sentinel("unhandled-objective-failure")
        objective = _TrackedObjective(study, sentinel, mode="failure")
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "objective", objective)
        _watch(refs, unsupported, "objective_sentinel", sentinel)
        failure_message = ""
        try:
            study.optimize(objective, n_trials=1)
        except RuntimeError as error:
            failure_message = str(error)
        if failure_message != "lifecycle objective failure":
            raise ProbeError(
                "case", f"unhandled objective error was {failure_message!r}"
            )
        states = [trial.state for trial in study.trials]
        if states != ["failed"]:
            raise ProbeError("case", f"unhandled objective states were {states!r}")
        checks.update(
            {
                "trial_count": len(states),
                "failure_reraised": True,
                "failure_message": failure_message,
            }
        )
        return checks, refs, unsupported

    if name == "callback_failure":
        study = _new_study(atune)
        objective_sentinel = _Sentinel("callback-objective")
        callback_sentinel = _Sentinel("callback-failure")
        objective = _TrackedObjective(study, objective_sentinel)
        callback = _TrackedCallback(study, callback_sentinel, mode="failure")
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "objective", objective)
        _watch(refs, unsupported, "callback", callback)
        _watch(refs, unsupported, "objective_sentinel", objective_sentinel)
        _watch(refs, unsupported, "callback_sentinel", callback_sentinel)
        callback_error = ""
        try:
            study.optimize(objective, n_trials=1, callbacks=[callback])
        except RuntimeError as error:
            callback_error = str(error)
        if callback_error != "lifecycle callback failure":
            raise ProbeError("case", f"callback error was {callback_error!r}")
        states = [trial.state for trial in study.trials]
        if states != ["complete"]:
            raise ProbeError("case", f"callback failure states were {states!r}")
        checks.update({"trial_count": len(states), "callback_error": callback_error})
        return checks, refs, unsupported

    if name == "stop":
        study = _new_study(atune)
        sentinel = _Sentinel("stop")
        objective = _TrackedObjective(study, sentinel, mode="stop")
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "objective", objective)
        _watch(refs, unsupported, "objective_sentinel", sentinel)
        study.optimize(objective, n_trials=TRIALS_PER_CASE)
        states = [trial.state for trial in study.trials]
        if states != ["complete"]:
            raise ProbeError("case", f"stop states were {states!r}")
        checks.update({"trial_count": len(states), "stopped_after_one": True})
        return checks, refs, unsupported

    if name == "abandoned_trial":
        study = _new_study(atune)
        trial = study.ask()
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "trial", trial)
        trial.suggest_float("x", 0.0, 1.0)
        del trial
        for _ in range(3):
            gc.collect()
        states = [item.state for item in study.trials]
        if states != ["failed"]:
            raise ProbeError("case", f"abandoned trial states were {states!r}")
        checks.update({"trial_count": len(states), "abandoned_state": states[0]})
        return checks, refs, unsupported

    if name == "queue_ownership":
        study = _new_study(atune)
        seen: list[float] = []
        study.enqueue({"x": 0.11})
        study.enqueue({"x": 0.22})
        stop_objective = _TrackedObjective(
            study,
            _Sentinel("queue-stop"),
            seen,
            mode="stop",
        )
        normal_objective = _TrackedObjective(study, _Sentinel("queue-normal"), seen)
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "stop_objective", stop_objective)
        _watch(refs, unsupported, "normal_objective", normal_objective)
        study.optimize(stop_objective, n_trials=TRIALS_PER_CASE)
        study.optimize(normal_objective, n_trials=1)
        study.enqueue({"x": 0.33})
        study.enqueue({"x": 0.44})
        failing = _TrackedObjective(
            study,
            _Sentinel("queue-failure"),
            seen,
            mode="failure",
            error_type=ValueError,
        )
        _watch(refs, unsupported, "failing_objective", failing)
        try:
            study.optimize(failing, n_trials=1)
        except ValueError:
            pass
        study.optimize(normal_objective, n_trials=1)
        expected = [0.11, 0.22, 0.33, 0.44]
        if seen != expected:
            raise ProbeError(
                "case", f"queue values were {seen!r}, expected {expected!r}"
            )
        checks.update({"seen": seen, "queue_preserved": True})
        return checks, refs, unsupported

    if name == "n_jobs_concurrency":
        study = _new_study(atune)
        sentinel = _Sentinel("parallel")
        values: list[float] = []
        objective = _TrackedObjective(study, sentinel, values)
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "objective", objective)
        _watch(refs, unsupported, "objective_sentinel", sentinel)
        study.optimize(objective, n_trials=TRIALS_PER_CASE, n_jobs=2)
        states = [trial.state for trial in study.trials]
        numbers = sorted(trial.number for trial in study.trials)
        if states != ["complete"] * TRIALS_PER_CASE or numbers != list(
            range(TRIALS_PER_CASE)
        ):
            raise ProbeError(
                "case",
                f"parallel result was states={states!r}, numbers={numbers!r}",
            )
        checks.update({"trial_count": len(states), "trial_numbers": numbers})
        return checks, refs, unsupported

    if name == "numpy_exports":
        study = _new_study(atune)
        sentinel = _Sentinel("numpy")
        objective = _TrackedObjective(study, sentinel)
        _watch(refs, unsupported, "study", study)
        _watch(refs, unsupported, "objective", objective)
        _watch(refs, unsupported, "objective_sentinel", sentinel)
        study.optimize(objective, n_trials=TRIALS_PER_CASE)
        dataframe = study.trials_dataframe()
        array_columns = []
        for column_name, column in dataframe.items():
            if isinstance(column, numpy.ndarray):
                array_columns.append(column_name)
                _watch(refs, unsupported, f"{column_name}_array", column)
        if not {"number", "value"}.issubset(array_columns):
            raise ProbeError("case", "trials_dataframe did not export NumPy arrays")
        number_column = dataframe["number"]
        value_column = dataframe["value"]

        multi_study = atune.create_study(
            direction=["minimize", "maximize"],
            seed=1,
        )
        multi_sentinel = _Sentinel("numpy-multiobjective")
        multi_objective = _TrackedObjective(
            multi_study,
            multi_sentinel,
            mode="multiobjective",
        )
        _watch(refs, unsupported, "multi_study", multi_study)
        _watch(refs, unsupported, "multi_objective", multi_objective)
        _watch(refs, unsupported, "multi_objective_sentinel", multi_sentinel)
        multi_study.optimize(multi_objective, n_trials=TRIALS_PER_CASE)
        multi_dataframe = multi_study.trials_dataframe()
        multi_array_columns = []
        for column_name, column in multi_dataframe.items():
            if isinstance(column, numpy.ndarray):
                multi_array_columns.append(column_name)
                _watch(refs, unsupported, f"multi_{column_name}_array", column)
        if not {"number", "values_0", "values_1"}.issubset(multi_array_columns):
            raise ProbeError(
                "case",
                "multiobjective trials_dataframe did not export NumPy arrays",
            )
        checks.update(
            {
                "rows": len(number_column),
                "number_dtype": str(number_column.dtype),
                "value_dtype": str(value_column.dtype),
                "numpy_array_columns": array_columns,
                "multiobjective_rows": len(multi_dataframe["number"]),
                "multiobjective_array_columns": multi_array_columns,
            }
        )
        return checks, refs, unsupported

    raise ProbeError("case", f"unknown case {name!r}")


def _run_cycle(
    atune: Any,
    numpy: Any,
    negative_control: bool,
    growth_control: bool,
) -> tuple[dict[str, Any], bool]:
    """Run all cases once and release each case's object graph."""

    case_results: dict[str, Any] = {}
    passed = True
    cycle_started = time.perf_counter_ns()
    for name in CASE_NAMES:
        case_started = time.perf_counter_ns()
        refs: dict[str, weakref.ReferenceType[Any]] = {}
        unsupported: list[str] = []
        checks: dict[str, Any] = {}
        error: dict[str, str] | None = None
        gc_garbage_before = len(gc.garbage)
        try:
            checks, refs, unsupported = _execute_case(
                name,
                atune,
                numpy,
                negative_control,
            )
        except Exception as caught:
            error = {"kind": getattr(caught, "kind", "case"), "message": str(caught)}
        release = _release(refs, unsupported, gc_garbage_before)
        case_passed = (
            error is None
            and not release["retained_objects"]
            and release["new_gc_garbage"] == 0
        )
        if not case_passed:
            passed = False
        case_results[name] = {
            "passed": case_passed,
            "checks": checks,
            "release": release,
            "elapsed_ms": round((time.perf_counter_ns() - case_started) / 1e6, 3),
            "error": error,
        }
    if growth_control:
        _GROWTH_HOLD.append(b"x" * GROWTH_CONTROL_BYTES_PER_CYCLE)
    retained = sorted(
        {
            label
            for case in case_results.values()
            for label in case["release"]["retained_objects"]
        }
    )
    unsupported = sorted(
        {
            label
            for case in case_results.values()
            for label in case["release"]["weakref_unsupported"]
        }
    )
    new_gc_garbage = sum(
        case["release"]["new_gc_garbage"] for case in case_results.values()
    )
    return (
        {
            "cases": case_results,
            "release": {
                "weakrefs_collected": not retained,
                "retained_objects": retained,
                "weakref_unsupported": unsupported,
                "new_gc_garbage": new_gc_garbage,
            },
            "elapsed_ms": round((time.perf_counter_ns() - cycle_started) / 1e6, 3),
        },
        passed,
    )


def _rss_bytes() -> int | None:
    """Read current resident bytes when the host exposes procfs."""

    try:
        statm = Path("/proc/self/statm").read_text(encoding="ascii").split()
        return int(statm[1]) * int(os.sysconf("SC_PAGE_SIZE"))
    except (FileNotFoundError, IndexError, OSError, ValueError):
        return None


def _snapshot(memory_observer: str) -> dict[str, Any]:
    """Capture metrics used by the bounded retention classifier."""

    if memory_observer == "tracemalloc":
        current, peak = tracemalloc.get_traced_memory()
    elif memory_observer == "none":
        current = None
        peak = None
    else:
        raise ProbeError(
            "memory_observer", f"unknown memory observer: {memory_observer}"
        )
    get_blocks: Callable[[], int] | None = getattr(sys, "getallocatedblocks", None)
    return {
        "tracemalloc_current_bytes": current,
        "tracemalloc_peak_bytes": peak,
        "allocated_blocks": get_blocks() if get_blocks is not None else None,
        "rss_bytes": _rss_bytes(),
    }


def _spool_workload(
    spool: Any,
    label: str,
    ordinal: int,
    workload: dict[str, Any],
) -> None:
    """Flush workload bookkeeping before taking a retention snapshot."""

    json.dump(
        {
            "kind": "workload",
            "label": label,
            "cycle": ordinal,
            "workload": workload,
        },
        spool,
        sort_keys=True,
        separators=(",", ":"),
    )
    spool.write("\n")
    spool.flush()


def _spool_snapshot(
    spool: Any,
    label: str,
    ordinal: int,
    memory_observer: str,
) -> None:
    """Flush one post-release snapshot separately from live workload data."""

    json.dump(
        {
            "kind": "snapshot",
            "label": label,
            "cycle": ordinal,
            "measurement_phase": "postrelease_spooled",
            **_snapshot(memory_observer),
        },
        spool,
        sort_keys=True,
        separators=(",", ":"),
    )
    spool.write("\n")
    spool.flush()


def _read_spooled_metrics(
    spool: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reload warmup and measured metrics after allocator tracing stops."""

    spool.seek(0)
    workloads: dict[tuple[str, int], dict[str, Any]] = {}
    snapshots: list[dict[str, Any]] = []
    for line in spool:
        entry = json.loads(line)
        key = (str(entry["label"]), int(entry["cycle"]))
        if entry["kind"] == "workload":
            workloads[key] = entry["workload"]
        elif entry["kind"] == "snapshot":
            snapshots.append(entry)
        else:
            raise ProbeError("evidence", f"unknown spool entry kind {entry['kind']!r}")

    warmup: list[dict[str, Any]] = []
    measured: list[dict[str, Any]] = []
    for snapshot in snapshots:
        label = str(snapshot["label"])
        cycle = int(snapshot["cycle"])
        key = (label, cycle)
        try:
            workload = workloads.pop(key)
        except KeyError as error:
            raise ProbeError(
                "evidence", f"snapshot has no matching workload: {key!r}"
            ) from error
        metric = {
            "cycle": cycle,
            "workload_cycle": cycle + 1,
            "tracemalloc_current_bytes": snapshot["tracemalloc_current_bytes"],
            "tracemalloc_peak_bytes": snapshot["tracemalloc_peak_bytes"],
            "allocated_blocks": snapshot["allocated_blocks"],
            "rss_bytes": snapshot["rss_bytes"],
            **workload,
            "label": label,
            "measurement_phase": snapshot["measurement_phase"],
        }
        if label == "warmup":
            warmup.append(metric)
        else:
            measured.append(metric)
    if workloads:
        raise ProbeError(
            "evidence", f"workload entries have no matching snapshots: {workloads!r}"
        )
    return warmup, measured


def _retention_report(
    warmup_metrics: list[dict[str, Any]],
    cycle_metrics: list[dict[str, Any]],
    baseline: dict[str, Any],
    cycle_passed: bool,
    memory_observer: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply fixed object and memory bounds without using RSS as a classifier."""

    failures: list[dict[str, Any]] = []
    if len(cycle_metrics) < MIN_MEASURED_CYCLES:
        failures.append(
            {
                "kind": "insufficient_cycles",
                "message": (
                    f"at least {MIN_MEASURED_CYCLES} measured cycles are required"
                ),
            }
        )
    if not cycle_passed:
        failures.append(
            {
                "kind": "workload",
                "message": "one or more lifecycle cases failed or retained objects",
            }
        )

    growth: list[dict[str, Any]] = []
    max_memory_growth: int | None = 0 if memory_observer == "tracemalloc" else None
    max_block_growth: int | None = 0 if memory_observer == "tracemalloc" else None
    if memory_observer == "tracemalloc":
        for metric in cycle_metrics:
            current = metric["tracemalloc_current_bytes"]
            baseline_current = baseline["tracemalloc_current_bytes"]
            memory_delta = current - baseline_current
            blocks = metric["allocated_blocks"]
            baseline_blocks = baseline["allocated_blocks"]
            block_delta = (
                blocks - baseline_blocks
                if blocks is not None and baseline_blocks is not None
                else None
            )
            if memory_delta > max_memory_growth:
                max_memory_growth = memory_delta
            if block_delta is not None and block_delta > max_block_growth:
                max_block_growth = block_delta
            growth.append(
                {
                    "cycle": metric["cycle"],
                    "tracemalloc_delta_bytes": memory_delta,
                    "allocated_blocks_delta": block_delta,
                    "rss_bytes": metric["rss_bytes"],
                }
            )
    else:
        growth = [
            {
                "cycle": metric["cycle"],
                "tracemalloc_delta_bytes": None,
                "allocated_blocks_delta": None,
                "rss_bytes": metric["rss_bytes"],
            }
            for metric in cycle_metrics
        ]

    if (
        memory_observer == "tracemalloc"
        and max_memory_growth > TRACEMALLOC_GROWTH_LIMIT_BYTES
    ):
        failures.append(
            {
                "kind": "memory_growth",
                "message": "tracemalloc retained growth exceeded the fixed bound",
                "max_delta_bytes": max_memory_growth,
                "limit_bytes": TRACEMALLOC_GROWTH_LIMIT_BYTES,
            }
        )
    if (
        memory_observer == "tracemalloc"
        and max_block_growth > ALLOCATED_BLOCK_GROWTH_LIMIT
    ):
        failures.append(
            {
                "kind": "allocated_block_growth",
                "message": "CPython allocated-block growth exceeded the fixed bound",
                "max_delta": max_block_growth,
                "limit": ALLOCATED_BLOCK_GROWTH_LIMIT,
            }
        )

    retained: set[str] = set()
    native_unsupported: set[str] = set()
    for metric in [*warmup_metrics, *cycle_metrics]:
        for case_name, case in metric["cases"].items():
            retained.update(case["release"]["retained_objects"])
            native_unsupported.update(
                label
                for label in case["release"]["weakref_unsupported"]
                if (
                    label in {"study", "trial"}
                    or label.endswith("_study")
                    or label.endswith("_trial")
                )
            )
            new_gc_garbage = case["release"]["new_gc_garbage"]
            if new_gc_garbage:
                failures.append(
                    {
                        "kind": "gc_garbage",
                        "message": (
                            "garbage collector left newly unreachable objects in "
                            "gc.garbage"
                        ),
                        "cycle": metric["cycle"],
                        "case": case_name,
                        "new_count": new_gc_garbage,
                    }
                )
            if case["error"] is not None:
                failures.append(
                    {
                        "kind": case["error"]["kind"],
                        "message": case["error"]["message"],
                    }
                )
    for label in sorted(retained):
        failures.append(
            {
                "kind": "retained_object",
                "message": f"weak-reference watch remained alive: {label}",
                "object": label,
            }
        )

    native_handle_release = {
        "status": "separate_sanitizer_gate_required",
        "unsupported_watch_labels": sorted(native_unsupported),
        "note": (
            "Study/Trial native handles may not support weak references; this "
            "probe does not claim sanitizer-level native release from that gap"
        ),
    }

    growth_available = memory_observer == "tracemalloc"
    report = {
        "memory_observer": memory_observer,
        "memory_metric": "tracemalloc_current_bytes" if growth_available else None,
        "growth_limit_bytes": TRACEMALLOC_GROWTH_LIMIT_BYTES,
        "growth_limit_derivation": (
            "fixed 64 KiB bound for the lifecycle workload; "
            "independent of observed snapshots and cycle count"
        ),
        "allocated_block_growth_limit": ALLOCATED_BLOCK_GROWTH_LIMIT,
        "growth_available": growth_available,
        "growth_status": "measured" if growth_available else "unavailable",
        "growth_gate": (
            None if growth_available else "separate_traced_growth_gate_required"
        ),
        "measurement_phase": "postrelease_spooled",
        "baseline_phase": baseline.get("measurement_phase", "postrelease_spooled"),
        "native_handle_release": native_handle_release,
        "warmup_baseline": baseline,
        "growth_by_cycle": growth,
        "max_tracemalloc_delta_bytes": max_memory_growth,
        "max_allocated_blocks_delta": max_block_growth,
        "rss_is_supplemental": True,
        "accepted": not failures if growth_available else None,
        "business_checks_accepted": not failures,
    }
    return report, failures


def _base_report(args: argparse.Namespace) -> dict[str, Any]:
    """Build an evidence object even when setup fails before import."""

    if args.negative_control:
        mode = "negative-control"
        control = {"kind": "retained_object_graph", "bytes_per_cycle": None}
    elif args.negative_growth_control:
        mode = "negative-growth-control"
        control = {
            "kind": "retained_python_byte_buffers",
            "bytes_per_cycle": GROWTH_CONTROL_BYTES_PER_CYCLE,
        }
    elif args.atune_free_control:
        mode = "atune-free-control"
        control = {"kind": "atune_free_numpy_import", "bytes_per_cycle": None}
    else:
        mode = "normal"
        control = {"kind": "none", "bytes_per_cycle": None}
    acceptance = _acceptance_contract(str(args.memory_observer))
    return {
        "schema": SCHEMA,
        "probe": PROBE_NAME,
        "mode": mode,
        "control": control,
        **acceptance,
        "passed": False,
        "interpreter": _interpreter_info(),
        "allocator": _allocator_info(str(args.allocator)),
        "package": {
            "name": "atune",
            "version": None,
            "distribution_version": None,
            "distribution_location": None,
            "direct_url": None,
            "origin": None,
            "installed": False,
            "source_shadow_paths": [],
        },
        "numpy": {
            "name": "numpy",
            "version": None,
            "distribution_version": None,
            "distribution_location": None,
            "origin": None,
            "installed": False,
        },
        "config": {
            "cycles": args.cycles,
            "warmup": args.warmup,
            "trials_per_case": TRIALS_PER_CASE,
            "memory_observer": args.memory_observer,
        },
        "cases": list(CASE_NAMES),
        "warmup_metrics": [],
        "cycle_metrics": [],
        "retention": {
            "memory_observer": args.memory_observer,
            "memory_metric": (
                "tracemalloc_current_bytes"
                if args.memory_observer == "tracemalloc"
                else None
            ),
            "growth_limit_bytes": TRACEMALLOC_GROWTH_LIMIT_BYTES,
            "growth_available": args.memory_observer == "tracemalloc",
            "growth_status": (
                "measured" if args.memory_observer == "tracemalloc" else "unavailable"
            ),
            "growth_gate": (
                None
                if args.memory_observer == "tracemalloc"
                else "separate_traced_growth_gate_required"
            ),
            "measurement_phase": "postrelease_spooled",
            "baseline_phase": "postrelease_spooled",
            "accepted": False,
            "business_checks_accepted": False,
            "rss_is_supplemental": True,
        },
        "native_handle_release": {
            "status": "separate_sanitizer_gate_required",
            "unsupported_watch_labels": [],
            "note": (
                "Study/Trial native handles may not support weak references; "
                "native release requires a separate sanitizer gate"
            ),
        },
        "failures": [],
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    """Write deterministic, human-readable JSON evidence."""

    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the probe and return its JSON-serializable evidence."""

    report = _base_report(args)
    allocator = report["allocator"]
    _validate_allocator_request(allocator)
    _validate_memory_observer(args, allocator)
    atune, numpy, package, numpy_info = _load_installed_packages(
        include_atune=not args.atune_free_control
    )
    report["numpy"] = numpy_info
    if package is None:
        report["pinned_references"] = _pin_rust_numpy_capsules()
        report["atune_modules"] = _atune_modules()
        if report["atune_modules"]:
            report["failures"] = [
                {
                    "kind": "atune_free_control",
                    "message": "the atune-free control imported atune",
                }
            ]
        report["passed"] = not report["failures"]
        return report
    report["package"] = package

    memory_observer = str(args.memory_observer)
    if memory_observer == "tracemalloc":
        tracemalloc.start(int(allocator["tracemalloc_frames"]))
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as spool:
        try:
            warmup_passed = True
            for ordinal in range(args.warmup):
                workload, passed = _run_cycle(
                    atune,
                    numpy,
                    args.negative_control,
                    args.negative_growth_control,
                )
                warmup_passed = warmup_passed and passed
                _spool_workload(spool, "warmup", ordinal, workload)
                del workload
                gc.collect()
                _spool_snapshot(spool, "warmup", ordinal, memory_observer)

            gc.collect()
            baseline = _snapshot(memory_observer)
            baseline["measurement_phase"] = "postrelease_spooled"
            measured_passed = True
            for ordinal in range(args.cycles):
                workload, passed = _run_cycle(
                    atune,
                    numpy,
                    args.negative_control,
                    args.negative_growth_control,
                )
                measured_passed = measured_passed and passed
                _spool_workload(spool, "measured", ordinal, workload)
                del workload
                gc.collect()
                _spool_snapshot(spool, "measured", ordinal, memory_observer)
        finally:
            if memory_observer == "tracemalloc":
                tracemalloc.stop()

        warmup_metrics, cycle_metrics = _read_spooled_metrics(spool)
        retention, failures = _retention_report(
            warmup_metrics,
            cycle_metrics,
            baseline,
            warmup_passed and measured_passed,
            memory_observer,
        )
        report["warmup_metrics"] = warmup_metrics
        report["cycle_metrics"] = cycle_metrics
        report["retention"] = retention
        report["native_handle_release"] = retention["native_handle_release"]
        report["failures"] = failures
        report["passed"] = not failures and package["installed"]
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; always retain setup/workload failure evidence."""

    parser = _parser()
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    try:
        report = run(args)
    except Exception as error:
        report = _base_report(args)
        report["failures"] = [
            {
                "kind": getattr(error, "kind", "probe"),
                "message": str(error),
            }
        ]
    _write_report(output, report)
    scope = report["acceptance_scope"]
    if report["passed"] and report["mode"] == "atune-free-control":
        print(f"atune-free control passed; evidence={output}")
        return 0
    if report["passed"]:
        print(f"lifecycle probe passed; acceptance_scope={scope}; evidence={output}")
        return 0
    print(
        f"lifecycle probe failed; acceptance_scope={scope}; evidence={output}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
