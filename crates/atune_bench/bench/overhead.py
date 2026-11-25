"""Pinned Python references for the atune.overhead version-1 timing protocol."""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PINS = {"optuna": "5.1.0", "rustuna": "0.3.1"}
BACKENDS = ("mem", "journal", "sqlite")
ROOT = Path(__file__).resolve().parents[3]


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def counts(value):
    try:
        result = [positive(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected comma-separated positive integers"
        ) from error
    if len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("duplicate trial counts")
    return result


def choices(value, allowed):
    result = value.split(",")
    if len(result) != len(set(result)) or any(item not in allowed for item in result):
        raise argparse.ArgumentTypeError(
            f"expected unique choices from {','.join(allowed)}"
        )
    return result


def pinned_module(name):
    expected = PINS[name]
    try:
        actual = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            f"{name}=={expected} required; package is not installed"
        ) from error
    if actual != expected:
        raise RuntimeError(f"{name}=={expected} required; installed {actual}")
    return importlib.import_module(name)


def probe(args):
    try:
        result = subprocess.run(
            args, cwd=ROOT, capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def quartile(sorted_samples, numerator):
    index, remainder = divmod((len(sorted_samples) - 1) * numerator, 4)
    high = index + bool(remainder)
    return (
        sorted_samples[index]
        + (sorted_samples[high] - sorted_samples[index]) * remainder / 4
    )


def make_storage(module, arm, backend, root):
    if arm == "optuna":
        if backend == "mem":
            return module.storages.InMemoryStorage()
        if backend == "journal":
            return module.storages.JournalStorage(
                module.storages.journal.JournalFileBackend(str(root / "study.journal"))
            )
        return module.storages.RDBStorage(f"sqlite:///{root / 'study.db'}")
    # rustuna 0.3.1 ships these three direct storage types (no Optuna wrapper).
    if backend == "mem":
        return module.storages.InMemoryStorage()
    if backend == "journal":
        return module.storages.JournalFileStorage(str(root / "study.journal"))
    return module.storages.SQLite3Storage(str(root / "study.db"))


def run_row(module, arm, backend, trials, repeat, seed, root):
    storage = make_storage(module, arm, backend, root)
    try:
        study = module.create_study(
            study_name="overhead",
            storage=storage,
            direction="minimize",
            sampler=module.samplers.RandomSampler(seed=seed),
        )
        window = min(trials, max(100, trials // 100))
        samples = []
        wall = time.perf_counter_ns()
        for number in range(trials):
            start = time.perf_counter_ns()
            trial = study.ask()
            trial.suggest_float("x", -1.0, 1.0)
            study.tell(trial.number, 0.0)
            elapsed = time.perf_counter_ns() - start
            if number >= trials - window:
                samples.append(elapsed)
        total_wall_ns = time.perf_counter_ns() - wall
        stored = study.get_trials()
        completed = sum(t.state == module.trial.TrialState.COMPLETE for t in stored)
        if (
            len(stored) != trials
            or completed != trials
            or any(t.values != [0.0] or "x" not in t.params for t in stored)
        ):
            raise RuntimeError(
                "storage did not contain requested completed zero-objective trials"
            )
        samples.sort()
        q1 = quartile(samples, 1)
        q3 = quartile(samples, 3)
        return {
            "arm": arm,
            "tool_version": PINS[arm],
            "backend": backend,
            "trials": trials,
            "repeat": repeat,
            "seed": seed,
            "window": window,
            "stored_trials": len(stored),
            "completed_trials": completed,
            "median_ns": quartile(samples, 2),
            "q1_ns": q1,
            "q3_ns": q3,
            "iqr_ns": q3 - q1,
            "total_wall_ns": total_wall_ns,
        }
    finally:
        if arm == "optuna" and backend == "sqlite":
            storage.remove_session()
            storage.engine.dispose()
        # rustuna's native handles close on drop; collect before directory cleanup.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=counts, required=True)
    parser.add_argument(
        "--backends", type=lambda s: choices(s, BACKENDS), default=list(BACKENDS)
    )
    parser.add_argument("--arms", type=lambda s: choices(s, PINS), default=list(PINS))
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--repeats", type=positive, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= args.seed + args.repeats - 1 <= 2**32 - 1:
        parser.error("repeat seeds must fit U32")
    try:
        modules = {arm: pinned_module(arm) for arm in args.arms}
    except (RuntimeError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    if "optuna" in modules:
        modules["optuna"].logging.set_verbosity(modules["optuna"].logging.ERROR)
    dirty = probe(["git", "status", "--porcelain"])
    report = {
        "schema": "atune.overhead",
        "version": 1,
        "protocol": "random-ask-suggest-tell-zero-v1",
        "identity": {
            "host": platform.node() or None,
            "os": sys.platform,
            "arch": platform.machine(),
            "toolchain": f"Python {platform.python_version()} ({sys.executable})",
            "commit": probe(["git", "rev-parse", "HEAD"]),
            "dirty": None if dirty is None else bool(dirty),
        },
        "cleanup_completed": False,
        "rows": [],
    }
    for arm, module in modules.items():
        for trials in args.trials:
            for backend in args.backends:
                for repeat in range(args.repeats):
                    with tempfile.TemporaryDirectory(
                        prefix="atune-overhead-"
                    ) as directory:
                        report["rows"].append(
                            run_row(
                                module,
                                arm,
                                backend,
                                trials,
                                repeat,
                                args.seed + repeat,
                                Path(directory),
                            )
                        )
                        gc.collect()
    report["cleanup_completed"] = True
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("arm backend trials repeat seed window median_ns iqr_ns total_wall_ns")
    for row in report["rows"]:
        print(
            "{arm} {backend} {trials} {repeat} {seed} {window} {median_ns:.1f} {iqr_ns:.1f} {total_wall_ns}".format(
                **row
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
