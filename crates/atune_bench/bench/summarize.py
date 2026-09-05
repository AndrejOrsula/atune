#!/usr/bin/env python3
"""Distil a kurobako run into the committed benchmark artifacts.

`kurobako run` emits one JSON record per study with every trial in it, which at
suite scale is tens of megabytes — regenerable, so not something to keep in git.
This script reduces it to three things that are worth keeping:

* `summary.json` — per (solver, problem): the mean best-so-far curve and the
  per-repeat final values **keyed by seed**, plus the provenance (versions,
  seed, repeats, and measured environment) the page cites. A few hundred
  kilobytes, and enough to redraw the page without the raw run.
* `RESULTS.md`   — the human-readable tables.
* `benchmark.html` — a self-contained page (inline SVG, no scripts, no fonts,
  no network) for publishing. The explanation page's marked aggregate and
  Ackley tables are rendered from the same summary by `--write`.

Usage:
    ./summarize.py --result out/result.json --out bench/ # distil + render
    ./summarize.py --summary bench/summary.json --out bench/ # re-render only
    ./summarize.py --summary bench/summary.json --check # check generated outputs
    ./summarize.py --summary bench/summary.json --write # update generated outputs

Deliberately dependency-free: it runs on a bare Python 3 with no venv, so the
page can be rebuilt on any machine that has the summary.

# The statistics, and why these

Raw objective values are incomparable across problems (Sphere lives near 0,
Rastrigin in the tens), so a cross-problem aggregate has to be scale-free. Three
are reported, each answering a different question and each with a different
failure mode, so a claim that survives all three is not a normalization artifact:

* **mean best ± sd, per problem** — the raw, uninterpreted measurement.
* **normalized score** — per (problem, repeat) cell, min-max the arms' finals to
  [0, 1] (0 = best arm in that cell), then average. Scale-free, but a single
  outlier arm compresses the rest. A cell where every arm ties is *dropped*
  rather than scored: scoring it 0 for everyone would hand every arm a free best
  place, and scoring it 1 a free worst one.
* **paired win rate vs a reference arm** — the fraction of (problem, repeat)
  cells where the arm's final beats the reference's. kurobako gives every arm
  the same seed for a given (problem, repeat), so the comparison is genuinely
  paired; ties count as half a win. Insensitive to scale and to outliers, but
  blind to the *size* of a win.

Three things this file gets deliberately right, each of which was wrong in an
earlier draft and silently moved the published table:

1. **Repeats are aligned by seed, never by arrival order.** `kurobako run
   --parallelism N` writes studies as they *finish*, so a cell's records arrive
   in an order that depends on machine timing. Pairing a sorted seed list
   against an arrival-ordered value list attributes finals to the wrong seed and
   makes the whole table non-reproducible across machines. Seeds and finals are
   therefore carried together from the first read to the last.
2. **A problem that is a reparameterization of another is not a second
   problem.** kurobako's `ln` wrapper turns a `UNIFORM [a, b]` axis into
   `LOG_UNIFORM [eᵃ, eᵇ]` and evaluates `f(ln x)`, so any sampler that works
   uniformly in log space produces the *same* trials as on the unwrapped
   problem. It is valuable protocol coverage and worthless as an independent
   data point — counting it doubles the weight of one landscape. Such problems
   are detected from the data (identical finals for every arm), reported, and
   excluded from the aggregates.
3. **Arms are only compared where they all ran.** An arm that declines a problem
   (atune's CMA-ES refuses a space with no continuous axis) would otherwise be
   averaged over an easier subset than its rivals. The aggregate runs over the
   problems every arm ran; the rest are listed with who abstained.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# The arm every "did the model help?" claim is measured against. kurobako's own
# uniform-random solver is deliberately preferred over atune's: a baseline
# supplied by the project being measured is a weak one to beat, and this arm
# shares no code with atune at all.
BASELINE = "kurobako-random"
BASELINE_FALLBACK = "atune-random"
# The arm the suite exists to compare against.
REFERENCE = "optuna-tpe"

# The public explanation page intentionally carries one small, readable table
# from the much larger benchmark artifact. Keep its replacement boundaries
# stable so a check can prove that the prose around it was not regenerated.
PUBLIC_ACKLEY_PROBLEM = "sigopt/evalset/Ackley(dim=6)"
PUBLIC_SUMMARY_PATH = "crates/atune_bench/bench/summary.json"
PUBLIC_AGGREGATE_BEGIN = (
    "<!-- BEGIN GENERATED BENCHMARK TABLE: cross-problem-aggregate -->"
)
PUBLIC_AGGREGATE_END = "<!-- END GENERATED BENCHMARK TABLE: cross-problem-aggregate -->"
PUBLIC_AGGREGATE_TABLE_HEADER = (
    "| Arm | normalized (0 = best) | mean rank | win rate vs `kurobako-random` | "
    "win rate vs `optuna-tpe` | note |"
)
PUBLIC_ACKLEY_BEGIN = "<!-- BEGIN GENERATED BENCHMARK TABLE: ackley-dim-6 -->"
PUBLIC_ACKLEY_END = "<!-- END GENERATED BENCHMARK TABLE: ackley-dim-6 -->"
PUBLIC_ACKLEY_TABLE_HEADER = (
    "| Arm | best (mean ± sd) | repeats | solver time / study |"
)
GENERATED_BLOCK_RE = re.compile(
    r"<!-- (?:BEGIN|END) GENERATED BENCHMARK TABLE:\s*.*?\s*-->"
)
GENERATED_BLOCK_PREFIX_RE = re.compile(r"<!-- (?:BEGIN|END) GENERATED BENCHMARK TABLE:")
PROVENANCE_SCHEMA = 1
PROVENANCE_PACKAGES = ("optuna", "scipy", "cmaes", "numpy", "kurobako")
_UNSET = object()
PYTHON_PROVENANCE_PROBE = """
import importlib.metadata as metadata
import json
import sys

names = ("optuna", "scipy", "cmaes", "numpy", "kurobako")
result = {"executable": sys.executable, "version": sys.version.split()[0]}
for name in names:
    try:
        result[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        result[name] = None
print(json.dumps(result, sort_keys=True))
""".strip()


def _default_command_runner(command):
    """Run a metadata-only command without invoking a shell."""
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            check=False,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _text_or_none(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _version_from_output(output):
    """Extract a version token, leaving an unparsable result unavailable."""
    output = _text_or_none(output)
    if output is None:
        return None
    for token in reversed(output.split()):
        token = token.strip(",;()")
        if re.fullmatch(
            r"v?(?:\d+\.)+\d+(?:(?:[.-]?)[A-Za-z][0-9A-Za-z.-]*)?"
            r"(?:\+[0-9A-Za-z.-]+)?",
            token,
        ):
            return token.lstrip("v")
    return None


def _cpu_model_from_text(cpuinfo_text):
    read_host_cpuinfo = cpuinfo_text is None
    if cpuinfo_text is None:
        try:
            cpuinfo_text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        except OSError:
            return _text_or_none(platform.processor())
    for line in cpuinfo_text.splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip().lower() in {"model name", "hardware", "machine"}:
            model = _text_or_none(value)
            if model is not None:
                return model
    if read_host_cpuinfo and cpuinfo_text:
        return _text_or_none(platform.processor())
    return None


def collect_provenance(
    repo_root=None,
    *,
    run_command=_default_command_runner,
    environment=None,
    now=None,
    platform_info=None,
    cpuinfo_text=None,
    cpu_count=_UNSET,
    python_executable=None,
    kurobako_version=None,
    git_sha=_UNSET,
    git_dirty=_UNSET,
):
    """Collect immutable run provenance, using ``None`` for unavailable facts.

    The command runner and environment are injectable so schema tests can prove
    both successful and unavailable metadata without running a benchmark or
    depending on this host's toolchain. ``python_executable`` is the interpreter
    used by the optional Optuna arm, not necessarily this script's interpreter.
    """
    repo_root = Path.cwd() if repo_root is None else Path(repo_root)
    environment = os.environ if environment is None else environment
    if python_executable is None:
        python_executable = environment.get("PYTHON")
    python_executable = _text_or_none(python_executable)

    if platform_info is None:
        platform_info = {
            "os": platform.system(),
            "arch": platform.machine(),
            "kernel": platform.release(),
        }
    else:
        platform_info = dict(platform_info)

    if now is None:
        now = datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    timestamp_utc = now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

    raw_sha = (
        _text_or_none(run_command(["git", "-C", str(repo_root), "rev-parse", "HEAD"]))
        if git_sha is _UNSET
        else _text_or_none(git_sha)
    )
    git_sha = (
        raw_sha.lower()
        if raw_sha and re.fullmatch(r"[0-9a-fA-F]{40}", raw_sha)
        else None
    )
    if git_dirty is _UNSET:
        raw_status = run_command(["git", "-C", str(repo_root), "status", "--porcelain"])
        git_dirty = None if raw_status is None else bool(raw_status.strip())
    elif not isinstance(git_dirty, bool) and git_dirty is not None:
        git_dirty = None

    raw_rust = run_command(["rustc", "--version", "--verbose"])
    rust_toolchain = _text_or_none(raw_rust)
    if kurobako_version is None:
        raw_kurobako = run_command(["kurobako", "--version"])
    else:
        raw_kurobako = kurobako_version
    kuroba_binary = _version_from_output(raw_kurobako)

    python = {"executable": None, "version": None}
    packages = {name: None for name in PROVENANCE_PACKAGES}
    if python_executable is not None:
        raw_python = run_command([python_executable, "-c", PYTHON_PROVENANCE_PROBE])
        if raw_python is not None:
            try:
                python_data = json.loads(raw_python)
            except (TypeError, ValueError):
                python_data = {}
            if not isinstance(python_data, dict):
                python_data = {}
            python["executable"] = _text_or_none(python_data.get("executable"))
            python["version"] = _text_or_none(python_data.get("version"))
            for name in PROVENANCE_PACKAGES:
                packages[name] = _text_or_none(python_data.get(name))

    actual_cpu_count = os.cpu_count() if cpu_count is _UNSET else cpu_count
    if (
        not isinstance(actual_cpu_count, int)
        or isinstance(actual_cpu_count, bool)
        or actual_cpu_count <= 0
    ):
        actual_cpu_count = None

    return {
        "schema": PROVENANCE_SCHEMA,
        "timestamp_utc": timestamp_utc,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "os": _text_or_none(platform_info.get("os")),
        "arch": _text_or_none(platform_info.get("arch")),
        "kernel": _text_or_none(platform_info.get("kernel")),
        "cpu_model": _cpu_model_from_text(cpuinfo_text),
        "cpu_count": actual_cpu_count,
        "rust_toolchain": rust_toolchain,
        "python": python,
        "packages": packages,
        "kurobako_binary": kuroba_binary,
    }


def read_studies(path: Path):
    """Yields one dict per study from kurobako's JSONL-ish output.

    kurobako writes a JSON array in practice-friendly form: one record per line,
    trailing commas, brackets on their own lines. Parse it line-wise rather than
    loading the whole array, so a multi-hundred-megabyte run streams.
    """
    with path.open() as handle:
        for line in handle:
            line = line.strip().rstrip(",")
            if not line or line in ("[", "]"):
                continue
            yield json.loads(line)


def problem_label(study) -> str:
    """A name that distinguishes problems the *spec* name does not.

    kurobako's `ln` wrapper leaves the wrapped problem's spec name alone: the
    `ln` of Ackley(dim=2) and plain Ackley(dim=2) both report
    `sigopt/evalset/Ackley(dim=2)`. Keying on the spec name alone therefore
    merges two different runs into one row and averages their curves together —
    silently. (The `sigopt` recipe's own integer/resolution variants *do* appear
    in the spec name, so only the wrappers need this.)
    """
    name = study["problem"]["spec"]["name"]
    recipe = study["problem"]["recipe"]
    if "ln" in recipe:
        return f"ln({name})"
    return name


def best_so_far(study):
    """The best-value curve of one study, one point per trial.

    kurobako reports a trial as a list of evaluations (one per pruning step);
    the suite's problems are single-step, so the last evaluation's first value
    is the trial's objective. A trial with no evaluation, or a non-finite one,
    carries the previous best forward — and until the *first* finite value
    arrives the curve has no defined best, which is reported as `None` rather
    than as an infinity that would poison every downstream mean (and serialize
    as the JSON-invalid token `Infinity`).
    """
    curve = []
    best = None
    for trial in study["trials"]:
        evaluations = trial.get("evaluations") or []
        if evaluations:
            values = evaluations[-1].get("values") or []
            if (
                values
                and math.isfinite(values[0])
                and (best is None or values[0] < best)
            ):
                best = values[0]
        curve.append(best)
    return curve


def elapsed_seconds(study):
    """Solver time only: ask + tell, excluding the objective evaluation.

    The suite's problems are microseconds of arithmetic, so wall-clock per study
    is dominated by the optimizer — but attributing the *problem's* time to the
    optimizer would still be wrong, and the arms pay different harness costs
    (see the page's caveat). Reported, never ranked on.
    """
    total = 0.0
    for trial in study["trials"]:
        for evaluation in trial.get("evaluations") or []:
            total += evaluation.get("ask_elapsed", 0.0) + evaluation.get(
                "tell_elapsed", 0.0
            )
    return total


def distil(result_path: Path) -> dict:
    """Reduces a raw run to the committed summary.

    Every per-repeat quantity is carried as a `(seed, value)` pair from here on:
    the records arrive in completion order, which is a function of machine
    timing, and the pairing across arms is only meaningful by seed.
    """
    runs = defaultdict(dict)  # (solver, problem) -> {seed: (curve, elapsed)}
    duplicate_seeds = []
    budgets, problems, solvers = set(), {}, set()
    solver_versions, problem_versions = {}, set()

    for study in read_studies(result_path):
        solver = study["solver"]["spec"]["name"]
        problem = problem_label(study)
        seed = study["seed"]
        key = (solver, problem)
        if seed in runs[key]:
            # Two studies claiming the same (arm, problem, seed) would make the
            # repeat count a lie; keep the first and report it rather than let a
            # dict update swallow one.
            duplicate_seeds.append([solver, problem, seed])
            continue
        runs[key][seed] = (best_so_far(study), elapsed_seconds(study))
        budgets.add(study["budget"])
        solvers.add(solver)
        solver_versions[solver] = (
            study["solver"]["spec"].get("attrs", {}).get("version", "")
        )
        problem_versions.add(
            study["problem"]["spec"].get("attrs", {}).get("version", "")
        )
        problems.setdefault(
            problem,
            {
                "dim": len(study["problem"]["spec"]["params_domain"]),
                "recipe": study["problem"]["recipe"],
            },
        )

    cells, short_studies, empty_studies = {}, 0, 0
    for (solver, problem), by_seed in sorted(runs.items()):
        seeds = sorted(by_seed)
        curves = [by_seed[s][0] for s in seeds]
        width = min(len(c) for c in curves)
        short_studies += sum(1 for c in curves if len(c) != width)
        finals = [c[-1] for c in curves]
        empty_studies += sum(1 for f in finals if f is None)
        # A study that never produced a finite value has no final to compare;
        # drop it from the statistics and count it, rather than inventing one.
        paired = [(s, f) for s, f in zip(seeds, finals) if f is not None]
        if not paired:
            continue
        kept_seeds = [s for s, _ in paired]
        kept_finals = [f for _, f in paired]
        mean_curve = [
            (
                statistics.fmean(v for v in (c[i] for c in curves) if v is not None)
                if any(c[i] is not None for c in curves)
                else None
            )
            for i in range(width)
        ]
        cells[f"{solver}\t{problem}"] = {
            "solver": solver,
            "problem": problem,
            "repeats": len(kept_finals),
            "mean_curve": mean_curve,
            "seeds": kept_seeds,
            "finals": kept_finals,
            "mean_final": statistics.fmean(kept_finals),
            "sd_final": statistics.stdev(kept_finals) if len(kept_finals) > 1 else 0.0,
            "mean_solver_seconds": statistics.fmean(by_seed[s][1] for s in seeds),
        }

    summary = {
        "budget": sorted(budgets),
        "solvers": sorted(solvers),
        "problems": problems,
        "cells": cells,
        "provenance": {
            "solver_versions": solver_versions,
            "problem_versions": sorted(v for v in problem_versions if v),
            "seeds": sorted({s for by_seed in runs.values() for s in by_seed}),
            "duplicate_seed_studies": duplicate_seeds,
            "short_studies": short_studies,
            "studies_without_a_finite_value": empty_studies,
        },
    }
    mark_reparameterizations(summary)
    return summary


def mark_reparameterizations(summary) -> None:
    """Flags problems that are a reparameterization of another problem present.

    kurobako's `ln` wrapper substitutes `ln x` for the parameter before calling
    the objective, so `ln(P)` and `P` are the *same* objective over the same
    landscape, reached through a different parameter encoding. That makes the
    exclusion structural, not statistical: it holds by construction, whatever
    the numbers say. Keeping it in a cross-problem aggregate would give one
    landscape double weight.

    The measured agreement is recorded anyway, because it is the evidence that
    both sides of the log transform are implemented correctly — and because the
    exceptions are informative: a sampler whose next point depends chaotically
    on its history (a GP whose hyperparameter fit is re-optimized every ask) can
    diverge from the ~1-ULP round-trip in `exp`/`ln`, which is why the flag does
    not require unanimity.
    """
    for label, meta in summary["problems"].items():
        meta.setdefault("aggregate", True)
        if not (label.startswith("ln(") and label.endswith(")")):
            continue
        base = label[3:-1]
        if base not in summary["problems"]:
            continue
        matched = compared = 0
        for solver in summary["solvers"]:
            here = summary["cells"].get(f"{solver}\t{label}")
            there = summary["cells"].get(f"{solver}\t{base}")
            if not here or not there:
                continue
            pairs = dict(zip(there["seeds"], there["finals"]))
            for seed, value in zip(here["seeds"], here["finals"]):
                if seed not in pairs:
                    continue
                compared += 1
                matched += math.isclose(value, pairs[seed], rel_tol=1e-9, abs_tol=1e-12)
        meta["aggregate"] = False
        meta["aggregate_excluded_because"] = (
            f"a log reparameterization of {base} — kurobako's `ln` wrapper evaluates the same "
            f"objective at `ln x`, so it is protocol coverage rather than an independent "
            f"problem (measured: {matched}/{compared} (arm, seed) cells reached an identical "
            f"final value)"
        )


def aggregate(summary):
    """Cross-problem aggregates per solver, over the problems every arm ran.

    Returns `(per-solver stats, the problem set used, the problems left out)`.
    """
    scored = [
        p for p, meta in summary["problems"].items() if meta.get("aggregate", True)
    ]
    present = {
        p: {c["solver"] for c in summary["cells"].values() if c["problem"] == p}
        for p in scored
    }
    everyone = set(summary["solvers"])
    common = sorted(p for p in scored if present[p] == everyone)
    omitted = {
        p: sorted(everyone - present[p]) for p in scored if present[p] != everyone
    }
    for label, meta in summary["problems"].items():
        if not meta.get("aggregate", True):
            omitted[label] = meta.get(
                "aggregate_excluded_because", "reparameterization"
            )

    normalized = defaultdict(list)
    ranks = defaultdict(list)
    wins = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(lambda: defaultdict(int))
    tied_cells = 0

    for problem in common:
        by_solver = {
            c["solver"]: dict(zip(c["seeds"], c["finals"]))
            for c in summary["cells"].values()
            if c["problem"] == problem
        }
        seeds = sorted(set().union(*(set(v) for v in by_solver.values())))

        for seed in seeds:
            cell = {s: v[seed] for s, v in by_solver.items() if seed in v}
            if not cell:
                continue
            low, high = min(cell.values()), max(cell.values())
            if high == low:
                # Every arm tied: the cell orders nothing. Scoring it would hand
                # each arm a free best (0.0) or worst (1.0) place.
                tied_cells += 1
            else:
                for solver, value in cell.items():
                    normalized[solver].append((value - low) / (high - low))
            for opponent in (BASELINE, BASELINE_FALLBACK, REFERENCE):
                if opponent not in cell:
                    continue
                for solver, value in cell.items():
                    if solver == opponent:
                        continue
                    counts[solver][opponent] += 1
                    if value < cell[opponent]:
                        wins[solver][opponent] += 1.0
                    elif value == cell[opponent]:
                        wins[solver][opponent] += 0.5

        # Average ranks, so an exact tie cannot be broken by solver name — two
        # arms that are bit-identical on a problem (two unscrambled Sobol
        # sequences are) must share a rank, not be ordered alphabetically.
        means = {s: statistics.fmean(v.values()) for s, v in by_solver.items() if v}
        order = sorted(means.items(), key=lambda kv: kv[1])
        index = 0
        while index < len(order):
            stop = index
            while stop + 1 < len(order) and order[stop + 1][1] == order[index][1]:
                stop += 1
            shared = statistics.fmean(range(index + 1, stop + 2))
            for solver, _ in order[index : stop + 1]:
                ranks[solver].append(shared)
            index = stop + 1

    out = {}
    for solver in summary["solvers"]:
        finals_sd = [
            c["sd_final"] for c in summary["cells"].values() if c["solver"] == solver
        ]
        out[solver] = {
            "normalized": (
                statistics.fmean(normalized[solver]) if normalized[solver] else None
            ),
            "mean_rank": statistics.fmean(ranks[solver]) if ranks[solver] else None,
            "win_rate": {
                opponent: wins[solver][opponent] / counts[solver][opponent]
                for opponent in counts[solver]
                if counts[solver][opponent]
            },
            # An arm whose every repeat lands on the same value is not "reliable";
            # it is unseeded (an unscrambled QMC sequence ignores the seed), so
            # its repeats are one sample shown n times.
            "deterministic": bool(finals_sd) and all(sd == 0.0 for sd in finals_sd),
        }
    return out, common, omitted, tied_cells


def baseline_arm(summary):
    """The neutral baseline if the run has one, else atune's own."""
    return BASELINE if BASELINE in summary["solvers"] else BASELINE_FALLBACK


# --- rendering --------------------------------------------------------------

PALETTE = [
    "#4c72b0",
    "#dd8452",
    "#55a868",
    "#c44e52",
    "#8172b3",
    "#937860",
    "#da8bc3",
    "#8c8c8c",
    "#ccb974",
    "#64b5cd",
    "#4878cf",
]

CAVEATS = [
    "These are synthetic single-objective problems from sigopt's evalset, not RL workloads. "
    "They measure the <em>samplers</em>; atune's schedulers (ASHA, median, DEHB, PBT, PB2, "
    "FreezeThaw) and the whole multi-fidelity path are not exercised here — no pruning, no "
    "intermediate values.",
    "The problem set and the seed were fixed before any result was read, and the script that "
    "produced them is committed next to this page. Two changes were made to that set after it "
    "was written, both forced by harness errors before any measurement: Rastrigin and "
    "RosenbrockLog moved to the only dimensions kurobako defines them at (8 and 11), and the "
    "all-integer problem moved into its own sub-matrix because atune's CMA-ES refuses a space "
    "with no continuous axis and a refusing arm aborts the entire run.",
    "Optuna runs at its library defaults (<code>TPESampler(multivariate=False, "
    "n_startup_trials=10)</code>). atune's TPE is a different TPE — same startup count and "
    "candidate count, different quantile rule — so <code>atune-tpe</code> vs "
    "<code>optuna-tpe</code> compares two implementations of an algorithm family, not one "
    "algorithm in two languages.",
    "Optuna's <code>GPSampler</code> — the natural counterpart to <code>atune-gp</code> — is "
    "absent because it requires <code>torch</code>, which this benchmark environment does not "
    "carry. Read <code>atune-gp</code> against <code>optuna-tpe</code> and "
    "<code>optuna-cmaes</code>.",
    "<code>atune-auto</code> is told the trial budget (<code>--budget</code>) because kurobako "
    "never transmits it and that arm's rule ladder is budget-dependent. No other arm receives "
    "it, and Optuna 4.9 has no equivalent auto-selector.",
    "Solver time is ask+tell only, and the arms pay different harness costs: kurobako's own "
    "random solver runs in-process, atune's arms are a subprocess exchanging JSON lines, and "
    "the Optuna arms add a Python round-trip per message. It is reported, never ranked on.",
    "No confidence intervals and no significance tests: the aggregates are point estimates over "
    "the repeats shown.",
]


def svg_curve(summary, problem, colors, width=520, height=260):
    """One small-multiple: the mean best-so-far vs trial, one line per arm.

    The y axis is log only when the problem's values are strictly positive AND
    span more than two decades — the case where a linear axis collapses every
    arm onto one flat line and a cliff. Otherwise it is linear. Shifting a
    negative range to force a log axis (Hartmann6 and Styblinski-Tang have
    negative optima) would distort the very shape the plot is there to show, so
    the scale is chosen per problem and named in the corner instead.
    """
    series = {
        cell["solver"]: [v for v in cell["mean_curve"]]
        for cell in summary["cells"].values()
        if cell["problem"] == problem
    }
    if not series:
        return ""
    span = max(len(c) for c in series.values())
    flat = [v for c in series.values() for v in c if v is not None and math.isfinite(v)]
    if not flat:
        return ""
    low, high = min(flat), max(flat)
    logarithmic = low > 0 and high / low > 100

    def transform(value):
        return math.log10(max(value, 1e-300)) if logarithmic else value

    def invert(position):
        return 10**position if logarithmic else position

    top, bottom = transform(high), transform(low)
    if top == bottom:
        top, bottom = bottom + 1.0, bottom - 1.0
    pad_l, pad_r, pad_t, pad_b = 46, 8, 12, 26
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b

    def point(index, value):
        x = pad_l + (plot_w * index / max(span - 1, 1))
        y = pad_t + plot_h * (1 - (transform(value) - bottom) / (top - bottom))
        return f"{x:.1f},{y:.1f}"

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="mean best value over repeats vs trial number for {problem}">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" class="frame"/>',
    ]
    for fraction in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * fraction
        value = invert(top - (top - bottom) * fraction)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{pad_l - 5}" y="{y + 3:.1f}" class="tick" text-anchor="end">{value:.3g}</text>'
        )
    for solver, curve in sorted(series.items()):
        path = " ".join(
            point(i, v)
            for i, v in enumerate(curve)
            if v is not None and math.isfinite(v)
        )
        if path:
            parts.append(
                f'<polyline points="{path}" fill="none" stroke="{colors[solver]}" stroke-width="1.6"/>'
            )
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.0f}" y="{height - 6}" class="tick" '
        f'text-anchor="middle">trial</text>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w - 2}" y="{pad_t + 10}" class="tick" text-anchor="end">'
        f'{"log y" if logarithmic else "linear y"}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def ordered_solvers(summary, agg):
    return sorted(
        summary["solvers"],
        key=lambda s: (agg[s]["normalized"] is None, agg[s]["normalized"] or 0.0),
    )


def render_markdown(summary, agg, common, omitted, tied, meta) -> str:
    base = baseline_arm(summary)
    lines = [
        "# atune benchmark results (kurobako)",
        "",
        f"- harness: kurobako {meta['kurobako_version']}, problems {meta['problem_versions']}",
        f"- budget: {meta['budget']} trials per study; repeats: {meta['repeats']}; "
        f"seeds: {meta['seed_range']}",
        f"- arms: {len(summary['solvers'])}; problems: {len(summary['problems'])} "
        f"({len(common)} used for the cross-problem aggregate)",
        *(
            [
                "- run: "
                + " at commit ".join(
                    p for p in (meta["run_date"], meta["run_commit"]) if p
                )
            ]
            if meta["run_date"] or meta["run_commit"]
            else []
        ),
        "",
        "## Cross-problem aggregate",
        "",
        f"Over the **{len(common)} problems every arm ran**. `normalized` is 0 for the best arm "
        f"in a cell and 1 for the worst; `mean rank` averages tied arms rather than ordering "
        f"them by name; win rates are paired by seed (a tie counts as half).",
        "",
        f"| Arm | normalized (0 = best) | mean rank | win rate vs `{base}` | "
        f"win rate vs `{REFERENCE}` | note |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for solver in ordered_solvers(summary, agg):
        a = agg[solver]
        norm = "—" if a["normalized"] is None else f"{a['normalized']:.3f}"
        rank = "—" if a["mean_rank"] is None else f"{a['mean_rank']:.2f}"
        vs_base = a["win_rate"].get(base)
        vs_ref = a["win_rate"].get(REFERENCE)
        note = "deterministic (ignores the seed)" if a["deterministic"] else ""
        note_cell = f" {note}" if note else ""
        lines.append(
            f"| `{solver}` | {norm} | {rank} | "
            f"{'—' if vs_base is None else f'{vs_base:.0%}'} | "
            f"{'—' if vs_ref is None else f'{vs_ref:.0%}'} |{note_cell} |"
        )

    if omitted:
        lines += ["", "### Left out of the aggregate", ""]
        for problem, why in sorted(omitted.items()):
            reason = (
                f"not run by {', '.join(f'`{s}`' for s in why)}"
                if isinstance(why, list)
                else why
            )
            lines.append(f"- `{problem}` — {reason}")
    if tied:
        lines += [
            "",
            f"{tied} (problem, repeat) cell(s) were an exact tie across every arm and are "
            "excluded from the normalized score (they order nothing).",
        ]

    lines += ["", "## Per problem — final best value (mean ± sd over repeats)", ""]
    for problem in sorted(summary["problems"]):
        cells = sorted(
            (c for c in summary["cells"].values() if c["problem"] == problem),
            key=lambda c: c["mean_final"],
        )
        if not cells:
            continue
        tag = (
            ""
            if summary["problems"][problem].get("aggregate", True)
            else " *(not aggregated)*"
        )
        lines += [
            f"### {problem}{tag}",
            "",
            "| Arm | best (mean ± sd) | repeats | solver time / study |",
            "|---|---:|---:|---:|",
        ]
        for cell in cells:
            lines.append(
                f"| `{cell['solver']}` | {cell['mean_final']:.6g} ± {cell['sd_final']:.3g} "
                f"| {cell['repeats']} | {cell['mean_solver_seconds'] * 1000:.1f} ms |"
            )
        lines.append("")
    return "\n".join(lines)


def _public_provenance_lines(summary, source_digest, source_path):
    provenance = summary.get("provenance", {})
    provenance = provenance if isinstance(provenance, dict) else {}
    run = provenance.get("run", {})
    run = run if isinstance(run, dict) else {}
    run_parts = [part for part in (run.get("date"), run.get("commit")) if part]
    run_stamp = " at commit ".join(run_parts) if run_parts else "unknown"
    provenance_json = json.dumps(
        provenance,
        sort_keys=True,
        separators=(",", ":"),
    )
    environment = provenance.get("environment")
    environment = environment if isinstance(environment, dict) else {}
    python_environment = environment.get("python")
    python_environment = (
        python_environment if isinstance(python_environment, dict) else {}
    )
    package_environment = environment.get("packages")
    package_environment = (
        package_environment if isinstance(package_environment, dict) else {}
    )

    def available(value):
        return value if value is not None and value != "" else "unavailable"

    environment_json = json.dumps(
        {
            "schema": available(environment.get("schema")),
            "timestamp_utc": available(environment.get("timestamp_utc")),
            "git_sha": available(environment.get("git_sha")),
            "git_dirty": available(environment.get("git_dirty")),
            "os": available(environment.get("os")),
            "arch": available(environment.get("arch")),
            "kernel": available(environment.get("kernel")),
            "cpu_model": available(environment.get("cpu_model")),
            "cpu_count": available(environment.get("cpu_count")),
            "rust_toolchain": available(environment.get("rust_toolchain")),
            "python": {
                "executable": available(python_environment.get("executable")),
                "version": available(python_environment.get("version")),
            },
            "packages": {
                name: available(package_environment.get(name))
                for name in PROVENANCE_PACKAGES
            },
            "kurobako_binary": available(environment.get("kurobako_binary")),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return [
        f"<!-- Source artifact: `{source_path}` -->",
        f"<!-- Source SHA-256: {source_digest or 'unknown'} -->",
        f"<!-- Artifact run: {run_stamp} -->",
        f"<!-- Artifact provenance: {provenance_json} -->",
        f"<!-- Environment provenance: {environment_json} -->",
    ]


def _render_public_table(
    summary,
    *,
    begin,
    end,
    header,
    separator,
    rows,
    source_digest,
    source_path,
):
    return "\n".join(
        [
            begin,
            *_public_provenance_lines(summary, source_digest, source_path),
            "",
            header,
            separator,
            *rows,
            end,
        ]
    )


def render_public_cross_problem_table(
    summary: dict,
    *,
    source_digest: str = "",
    source_path: str = PUBLIC_SUMMARY_PATH,
) -> str:
    """Render the aggregate table quoted by the explanation page."""
    aggregate_rows, _common, _omitted, _tied = aggregate(summary)
    base = baseline_arm(summary)
    rows = []
    for solver in ordered_solvers(summary, aggregate_rows):
        arm = aggregate_rows[solver]
        vs_base = arm["win_rate"].get(base)
        vs_ref = arm["win_rate"].get(REFERENCE)
        note = "deterministic (ignores the seed)" if arm["deterministic"] else ""
        normalized = "—" if arm["normalized"] is None else f"{arm['normalized']:.3f}"
        mean_rank = "—" if arm["mean_rank"] is None else f"{arm['mean_rank']:.2f}"
        baseline_rate = "—" if vs_base is None else f"{vs_base:.0%}"
        reference_rate = "—" if vs_ref is None else f"{vs_ref:.0%}"
        note_cell = f" {note}" if note else ""
        rows.append(
            f"| `{solver}` | {normalized} | {mean_rank} | {baseline_rate} | "
            f"{reference_rate} |{note_cell} |"
        )
    return _render_public_table(
        summary,
        begin=PUBLIC_AGGREGATE_BEGIN,
        end=PUBLIC_AGGREGATE_END,
        header=PUBLIC_AGGREGATE_TABLE_HEADER,
        separator="|---|---:|---:|---:|---:|---|",
        rows=rows,
        source_digest=source_digest,
        source_path=source_path,
    )


def render_public_ackley_table(
    summary: dict,
    *,
    source_digest: str = "",
    source_path: str = PUBLIC_SUMMARY_PATH,
) -> str:
    """Render the Ackley table quoted by the explanation page."""
    cells = sorted(
        (
            cell
            for cell in summary.get("cells", {}).values()
            if cell.get("problem") == PUBLIC_ACKLEY_PROBLEM
        ),
        key=lambda cell: (cell["mean_final"], cell["solver"]),
    )
    if not cells:
        raise ValueError(f"summary has no cells for {PUBLIC_ACKLEY_PROBLEM!r}")
    rows = [
        f"| `{cell['solver']}` | {cell['mean_final']:.6g} ± {cell['sd_final']:.3g} "
        f"| {cell['repeats']} | {cell['mean_solver_seconds'] * 1000:.1f} ms |"
        for cell in cells
    ]
    return _render_public_table(
        summary,
        begin=PUBLIC_ACKLEY_BEGIN,
        end=PUBLIC_ACKLEY_END,
        header=PUBLIC_ACKLEY_TABLE_HEADER,
        separator="|---|---:|---:|---:|",
        rows=rows,
        source_digest=source_digest,
        source_path=source_path,
    )


PUBLIC_BLOCKS = (
    (PUBLIC_AGGREGATE_BEGIN, PUBLIC_AGGREGATE_END),
    (PUBLIC_ACKLEY_BEGIN, PUBLIC_ACKLEY_END),
)


def _document_markers_are_valid(document: str) -> bool:
    """Reject unknown, empty-label, and unterminated generated markers."""
    prefixes = GENERATED_BLOCK_PREFIX_RE.findall(document)
    markers = GENERATED_BLOCK_RE.findall(document)
    if len(prefixes) != len(markers):
        return False
    known_markers = {marker for pair in PUBLIC_BLOCKS for marker in pair}
    return all(marker in known_markers for marker in markers)


def _replace_public_block(document, generated, begin, end, header, headings):
    begin_count = document.count(begin)
    end_count = document.count(end)
    if begin_count or end_count:
        if begin_count != 1 or end_count != 1:
            raise ValueError("benchmark table markers must occur exactly once")
        start = document.index(begin)
        end_marker = document.find(end, start)
        if end_marker < 0:
            raise ValueError("benchmark table markers are out of order")
        finish = end_marker + len(end)
        return document[:start] + generated + document[finish:]

    heading_end = max(
        (
            document.find(heading) + len(heading)
            for heading in headings
            if document.find(heading) >= 0
        ),
        default=-1,
    )
    table_start = document.find(header, heading_end)
    if table_start < 0:
        raise ValueError(f"documentation has no table for {header!r}")

    table_end = table_start
    for line in document[table_start:].splitlines(keepends=True):
        if not line.startswith("|"):
            break
        table_end += len(line)
    suffix = document[table_end:]
    separator = (
        "\n" if suffix.startswith("\n") and not suffix.startswith("\n\n") else ""
    )
    return document[:table_start] + generated + separator + suffix


def public_benchmark_tables_match(document: str, generated_blocks: dict) -> bool:
    """Return whether every known generated block exactly matches its render."""
    if not _document_markers_are_valid(document):
        return False
    for begin, end in PUBLIC_BLOCKS:
        generated = generated_blocks.get(begin)
        if generated is None:
            continue
        if document.count(begin) != 1 or document.count(end) != 1:
            return False
        start = document.index(begin)
        end_marker = document.find(end, start)
        if end_marker < 0:
            return False
        finish = end_marker + len(end)
        if document[start:finish] != generated:
            return False
    return True


def replace_public_benchmark_tables(document: str, generated_blocks: dict) -> str:
    """Replace all generated blocks, bootstrapping unmarked tables."""
    if not _document_markers_are_valid(document):
        markers = GENERATED_BLOCK_RE.findall(document)
        if len(GENERATED_BLOCK_PREFIX_RE.findall(document)) != len(markers):
            raise ValueError(
                "documentation contains malformed generated benchmark markers"
            )
        known_markers = {marker for pair in PUBLIC_BLOCKS for marker in pair}
        unknown_markers = sorted(
            set(marker for marker in markers if marker not in known_markers)
        )
        raise ValueError(
            "documentation contains generated benchmark blocks without a renderer: "
            + ", ".join(unknown_markers)
        )

    document = _replace_public_block(
        document,
        generated_blocks[PUBLIC_AGGREGATE_BEGIN],
        PUBLIC_AGGREGATE_BEGIN,
        PUBLIC_AGGREGATE_END,
        PUBLIC_AGGREGATE_TABLE_HEADER,
        ("### Cross-problem aggregate",),
    )
    return _replace_public_block(
        document,
        generated_blocks[PUBLIC_ACKLEY_BEGIN],
        PUBLIC_ACKLEY_BEGIN,
        PUBLIC_ACKLEY_END,
        PUBLIC_ACKLEY_TABLE_HEADER,
        ("### " + PUBLIC_ACKLEY_PROBLEM, "### One problem in full"),
    )


def render_public_benchmark_blocks(
    summary, *, source_digest="", source_path=PUBLIC_SUMMARY_PATH
):
    return {
        PUBLIC_AGGREGATE_BEGIN: render_public_cross_problem_table(
            summary,
            source_digest=source_digest,
            source_path=source_path,
        ),
        PUBLIC_ACKLEY_BEGIN: render_public_ackley_table(
            summary,
            source_digest=source_digest,
            source_path=source_path,
        ),
    }


def public_ackley_table_matches(document: str, generated: str) -> bool:
    """Return whether the Ackley block matches, with all markers validated."""
    if not _document_markers_are_valid(document):
        return False
    return public_benchmark_tables_match(
        document,
        {PUBLIC_ACKLEY_BEGIN: generated},
    )


def replace_public_ackley_table(document: str, generated: str) -> str:
    """Replace the Ackley block, bootstrapping the first marked render."""
    if not _document_markers_are_valid(document):
        raise ValueError(
            "documentation contains malformed or unknown generated benchmark markers"
        )
    return _replace_public_block(
        document,
        generated,
        PUBLIC_ACKLEY_BEGIN,
        PUBLIC_ACKLEY_END,
        PUBLIC_ACKLEY_TABLE_HEADER,
        ("### " + PUBLIC_ACKLEY_PROBLEM, "### One problem in full"),
    )


def replace_public_cross_problem_table(document: str, generated: str) -> str:
    """Replace the cross-problem aggregate block, bootstrapping its table."""
    if not _document_markers_are_valid(document):
        raise ValueError(
            "documentation contains malformed or unknown generated benchmark markers"
        )
    return _replace_public_block(
        document,
        generated,
        PUBLIC_AGGREGATE_BEGIN,
        PUBLIC_AGGREGATE_END,
        PUBLIC_AGGREGATE_TABLE_HEADER,
        ("### Cross-problem aggregate",),
    )


def update_public_ackley_doc(
    summary_path: Path, docs_path: Path, *, write: bool
) -> bool:
    """Check or update the public benchmark tables from one committed summary.

    Returns ``True`` when the document already matched (or was updated) and
    ``False`` only for check-mode drift. The caller owns the CLI exit status.
    """
    source_bytes = summary_path.read_bytes()
    summary = json.loads(source_bytes)
    generated_blocks = render_public_benchmark_blocks(
        summary,
        source_digest=hashlib.sha256(source_bytes).hexdigest(),
    )
    document = docs_path.read_text(encoding="utf-8")
    if public_benchmark_tables_match(document, generated_blocks):
        return True
    if not write:
        return False
    updated = replace_public_benchmark_tables(document, generated_blocks)
    docs_path.write_text(updated, encoding="utf-8")
    return True


def render_generated_outputs(summary: dict) -> dict:
    """Render every committed output owned by a distilled summary."""
    agg, common, omitted, tied = aggregate(summary)
    replay_args = argparse.Namespace(
        run_date="",
        commit="",
    )
    meta = build_meta(summary, replay_args)
    return {
        "RESULTS.md": render_markdown(summary, agg, common, omitted, tied, meta),
        "benchmark.html": render_html(summary, agg, common, omitted, tied, meta),
    }


def generated_output_mismatches(
    summary_path: Path,
    artifact_dir: Path,
    docs_path: Path,
):
    """List stale outputs derived from one summary, including docs blocks."""
    source_bytes = summary_path.read_bytes()
    summary = json.loads(source_bytes)
    rendered = render_generated_outputs(summary)
    mismatches = []

    expected_summary = source_bytes
    summary_output = artifact_dir / "summary.json"
    try:
        actual_summary = summary_output.read_bytes()
    except OSError:
        actual_summary = None
    if actual_summary != expected_summary:
        mismatches.append("summary.json")

    for name, expected in rendered.items():
        path = artifact_dir / name
        try:
            actual = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            actual = None
        if actual != expected:
            mismatches.append(name)

    generated_blocks = render_public_benchmark_blocks(
        summary,
        source_digest=hashlib.sha256(source_bytes).hexdigest(),
    )
    try:
        document = docs_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        document = None
    if document is None or not public_benchmark_tables_match(
        document, generated_blocks
    ):
        mismatches.append(docs_path.name)
    return mismatches


def write_generated_outputs(
    summary_path: Path,
    artifact_dir: Path,
    docs_path: Path,
) -> None:
    """Write generated RESULTS/HTML and every generated documentation block."""
    source_bytes = summary_path.read_bytes()
    summary = json.loads(source_bytes)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "summary.json").write_bytes(source_bytes)
    for name, rendered in render_generated_outputs(summary).items():
        (artifact_dir / name).write_text(rendered, encoding="utf-8")
    generated_blocks = render_public_benchmark_blocks(
        summary,
        source_digest=hashlib.sha256(source_bytes).hexdigest(),
    )
    document = docs_path.read_text(encoding="utf-8")
    docs_path.write_text(
        replace_public_benchmark_tables(document, generated_blocks),
        encoding="utf-8",
    )


PAGE_CSS = """
:root { color-scheme: light dark; --fg:#1a1a1a; --muted:#5b6169; --bg:#ffffff;
        --line:#d8dce2; --card:#f7f8fa; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e7e9ec; --muted:#9aa2ad; --bg:#14161a; --line:#2c313a; --card:#1b1e24; }
}
body { margin:0 auto; padding:2rem 1.25rem 4rem; max-width:1100px; background:var(--bg);
       color:var(--fg); font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
h1 { font-size:1.7rem; margin:0 0 .25rem; } h2 { font-size:1.2rem; margin:2.2rem 0 .6rem; }
h3 { font-size:.95rem; margin:0 0 .4rem; font-weight:600; }
p.lede, .note { color:var(--muted); }
.note { font-size:.87rem; border-left:3px solid var(--line); padding:.1rem 0 .1rem .8rem; margin:1rem 0; }
.note ul { margin:.35rem 0 0; padding-left:1.1rem; } .note li { margin:.3rem 0; }
table { border-collapse:collapse; width:100%; font-size:.88rem; margin:.5rem 0 1rem; }
th,td { text-align:right; padding:.32rem .5rem; border-bottom:1px solid var(--line); }
th:first-child, td:first-child { text-align:left; }
th:last-child, td:last-child { text-align:left; }
th { font-weight:600; color:var(--muted); }
code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.9em; }
.grid-plots { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr)); gap:1.1rem; }
.card { background:var(--card); border:1px solid var(--line); border-radius:9px; padding:.8rem .9rem; }
.card svg { width:100%; height:auto; display:block; }
.card .sub { color:var(--muted); font-size:.76rem; margin:-.2rem 0 .3rem; }
.frame { fill:none; stroke:var(--line); }
.grid { stroke:var(--line); stroke-dasharray:2 3; }
.tick { fill:var(--muted); font-size:10px; font-family:inherit; }
.legend { display:flex; flex-wrap:wrap; gap:.5rem .9rem; margin:.6rem 0 1.4rem; font-size:.82rem; }
.legend span { display:inline-flex; align-items:center; gap:.35rem; }
.swatch { width:14px; height:3px; border-radius:2px; display:inline-block; }
.scroll { overflow-x:auto; }
"""


def render_html(summary, agg, common, omitted, tied, meta) -> str:
    colors = {
        s: PALETTE[i % len(PALETTE)] for i, s in enumerate(sorted(summary["solvers"]))
    }
    base = baseline_arm(summary)
    atune_arms = sum(1 for s in summary["solvers"] if s.startswith("atune-"))
    optuna_arms = sorted(s for s in summary["solvers"] if s.startswith("optuna-"))

    rows = []
    for solver in ordered_solvers(summary, agg):
        a = agg[solver]
        vs_base = a["win_rate"].get(base)
        vs_ref = a["win_rate"].get(REFERENCE)
        rows.append(
            "<tr><td><code>{s}</code></td><td>{n}</td><td>{r}</td><td>{b}</td><td>{f}</td>"
            "<td>{note}</td></tr>".format(
                s=solver,
                n="—" if a["normalized"] is None else f"{a['normalized']:.3f}",
                r="—" if a["mean_rank"] is None else f"{a['mean_rank']:.2f}",
                b="—" if vs_base is None else f"{vs_base:.0%}",
                f="—" if vs_ref is None else f"{vs_ref:.0%}",
                note="deterministic — ignores the seed" if a["deterministic"] else "",
            )
        )

    plots = []
    for problem in sorted(summary["problems"]):
        cells = sorted(
            (c for c in summary["cells"].values() if c["problem"] == problem),
            key=lambda c: c["mean_final"],
        )
        if not cells:
            continue
        aggregated = summary["problems"][problem].get("aggregate", True)
        table = "".join(
            f"<tr><td><code>{c['solver']}</code></td>"
            f"<td>{c['mean_final']:.5g} ± {c['sd_final']:.2g}</td></tr>"
            for c in cells[:4]
        )
        sub = f"mean of {cells[0]['repeats']} repeats" + (
            "" if aggregated else " — reparameterization, not in the aggregate"
        )
        plots.append(
            f'<div class="card"><h3>{problem}</h3><p class="sub">{sub}</p>'
            f"{svg_curve(summary, problem, colors)}"
            f'<div class="scroll"><table><thead><tr><th>top arms</th><th>best (mean ± sd)</th></tr>'
            f"</thead><tbody>{table}</tbody></table></div></div>"
        )

    legend = "".join(
        f'<span><i class="swatch" style="background:{colors[s]}"></i><code>{s}</code></span>'
        for s in sorted(summary["solvers"])
    )
    left_out = "".join(
        "<li><code>{p}</code> — {why}</li>".format(
            p=problem,
            why=(
                "not run by " + ", ".join(f"<code>{s}</code>" for s in why)
                if isinstance(why, list)
                else why
            ),
        )
        for problem, why in sorted(omitted.items())
    )
    caveats = "".join(f"<li>{c}</li>" for c in CAVEATS)
    reference = (
        ", ".join(f"<code>{s}</code>" for s in optuna_arms)
        if optuna_arms
        else "no Optuna reference arm (this run had no Python environment)"
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>atune — kurobako benchmark</title>
<style>{PAGE_CSS}</style></head>
<body>
<h1>atune — kurobako benchmark</h1>
<p class="lede">{atune_arms} atune sampler arms against {reference}
(Optuna {meta['optuna_version']}), run through Optuna's own benchmark harness
(<code>kurobako {meta['kurobako_version']}</code>) on {len(summary['problems'])} problems &times;
{meta['repeats']} repeats at a budget of {meta['budget']} trials. Lower is better everywhere;
every arm of a given (problem, repeat) sees the same seed, so the comparisons are paired.{
    f" Run {meta['run_date']}" if meta['run_date'] else ""}{
    f" at commit <code>{meta['run_commit']}</code>" if meta['run_commit'] else ""}{
    "." if meta['run_date'] or meta['run_commit'] else ""}</p>

<h2>Cross-problem aggregate</h2>
<p class="lede">Over the {len(common)} problems every arm ran. <code>normalized</code> is 0 for the
best arm in a cell and 1 for the worst; <code>mean rank</code> averages tied arms rather than
ordering them by name; win rates are paired by seed, a tie counting as half.</p>
<div class="scroll"><table>
<thead><tr><th>Arm</th><th>normalized (0 = best)</th><th>mean rank</th>
<th>win rate vs <code>{base}</code></th><th>win rate vs <code>{REFERENCE}</code></th>
<th></th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<div class="note">Left out of the aggregate:<ul>{left_out or '<li>nothing</li>'}</ul></div>

<h2>Convergence</h2>
<div class="legend">{legend}</div>
<div class="grid-plots">{''.join(plots)}</div>

<h2>How to read this</h2>
<div class="note"><ul>{caveats}</ul></div>

<p class="note">Generated by <code>crates/atune_bench/bench/summarize.py</code>; run seed
{meta['seed_range']}, {meta['repeats']} repeats. Reproduce with
<code>crates/atune_bench/bench/run_suite.sh</code>.</p>
</body></html>
"""


def build_meta(summary, args) -> dict:
    """The provenance line, measured from the run rather than asserted.

    kurobako stamps the versions it used into every study record — its own
    solver/problem crates, and for the reference arm the Optuna and kurobako-py
    versions the bridge reported. Those are what the page must cite; a
    command-line default would keep saying `4.9.0` a year after the environment
    moved on.
    """
    provenance = summary.get("provenance", {})
    seeds = provenance.get("seeds") or []
    optuna = ""
    for solver, version in provenance.get("solver_versions", {}).items():
        if solver.startswith("optuna-") and "optuna=" in version:
            optuna = version.split("optuna=")[1].split(",")[0].strip()
            break
    repeats = max((c["repeats"] for c in summary["cells"].values()), default=0)
    # The run stamp persisted by main() at distil time wins over the command
    # line, so a `--summary` replay keeps the original run's identity.
    run = provenance.get("run", {})
    environment = provenance.get("environment")
    if isinstance(environment, dict):
        kuroba_version = environment.get("kurobako_binary") or "(unavailable)"
    else:
        # Historical summaries predate environment provenance. Preserve their
        # measured values, but do not recover a harness version from a CLI
        # default that was never persisted in the artifact.
        kuroba_version = "(unavailable)"
    return {
        "repeats": repeats,
        "seed_range": (
            f"{seeds[0]}–{seeds[-1]}"
            if len(seeds) > 1
            else (str(seeds[0]) if seeds else "?")
        ),
        "budget": ", ".join(str(b) for b in summary["budget"]),
        "kurobako_version": kuroba_version,
        "problem_versions": ", ".join(provenance.get("problem_versions") or ["?"]),
        "optuna_version": optuna or "(absent)",
        "run_date": run.get("date") or args.run_date,
        "run_commit": run.get("commit") or args.commit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, help="raw kurobako run output")
    parser.add_argument(
        "--summary", type=Path, help="a previously distilled summary.json"
    )
    parser.add_argument("--out", type=Path, help="directory for the artifacts")
    public_mode = parser.add_mutually_exclusive_group()
    public_mode.add_argument(
        "--check",
        action="store_true",
        help="check all generated outputs against --summary",
    )
    public_mode.add_argument(
        "--write",
        action="store_true",
        help="update all generated outputs from --summary",
    )
    parser.add_argument(
        "--docs",
        "--public-doc",
        dest="public_doc",
        type=Path,
        default=Path("docs/explanation/benchmarks.md"),
        help="public benchmark explanation page (for --check/--write)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        help="repository root for git provenance (defaults to the current directory)",
    )
    parser.add_argument(
        "--python",
        dest="python_executable",
        help="Python interpreter used by the optional Optuna arm",
    )
    parser.add_argument(
        "--source-git-sha",
        help="full source-tree git SHA captured before output creation",
    )
    parser.add_argument(
        "--source-git-dirty",
        choices=("true", "false", "unknown"),
        help="source-tree dirty state captured before output creation",
    )
    parser.add_argument(
        "--kurobako-version",
        help="the installed kurobako harness version, when already measured",
    )
    parser.add_argument(
        "--run-date",
        default="",
        help="the date the suite ran (ISO), stamped into the provenance because "
        "neither kurobako's records nor the artifacts carry one otherwise",
    )
    parser.add_argument(
        "--commit",
        default="",
        help="the measured tree's commit (append `+dirty` when the worktree "
        "was not clean), stamped for the same reason as --run-date",
    )
    args = parser.parse_args()

    if args.check or args.write:
        if args.result or not args.summary:
            parser.error("--check/--write require --summary and do not accept --result")
        artifact_dir = args.out or args.summary.parent
        if args.write:
            write_generated_outputs(
                args.summary,
                artifact_dir,
                args.public_doc,
            )
            mismatches = []
        else:
            mismatches = generated_output_mismatches(
                args.summary,
                artifact_dir,
                args.public_doc,
            )
        if mismatches:
            raise SystemExit(
                f"generated benchmark output drift: {', '.join(mismatches)}; "
                f"run --write with --summary {args.summary}"
            )
        print(
            f"{'updated' if args.write else 'checked'} generated benchmark outputs "
            f"in {artifact_dir} and {args.public_doc} from {args.summary}"
        )
        return

    if not args.out:
        parser.error("--out is required unless --check or --write is used")
    if not args.result and not args.summary:
        parser.error("pass --result or --summary")

    written = ["RESULTS.md", "benchmark.html"]
    if args.result:
        summary = distil(args.result)
        source_git_dirty = _UNSET
        if args.source_git_dirty is not None:
            source_git_dirty = {
                "true": True,
                "false": False,
                "unknown": None,
            }[args.source_git_dirty]
        summary.setdefault("provenance", {})["environment"] = collect_provenance(
            repo_root=args.repo_root,
            environment=os.environ,
            python_executable=args.python_executable,
            kurobako_version=args.kurobako_version,
            git_sha=(_UNSET if args.source_git_sha is None else args.source_git_sha),
            git_dirty=source_git_dirty,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        # Persist the run stamp inside the summary, so a later `--summary`
        # replay re-renders the pages with the ORIGINAL run's date and commit
        # rather than the replay's.
        if args.run_date or args.commit:
            summary.setdefault("provenance", {})["run"] = {
                "date": args.run_date,
                "commit": args.commit,
            }
        (args.out / "summary.json").write_text(
            json.dumps(summary, indent=1, sort_keys=True)
        )
        written.insert(0, "summary.json")
    elif args.summary:
        source_bytes = args.summary.read_bytes()
        summary = json.loads(source_bytes)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_bytes(source_bytes)
        written.insert(0, "summary.json")
    else:
        raise AssertionError("validated --result/--summary above")

    agg, common, omitted, tied = aggregate(summary)
    meta = build_meta(summary, args)
    (args.out / "RESULTS.md").write_text(
        render_markdown(summary, agg, common, omitted, tied, meta)
    )
    (args.out / "benchmark.html").write_text(
        render_html(summary, agg, common, omitted, tied, meta)
    )

    provenance = summary.get("provenance", {})
    for label, count in (
        (
            "studies with a duplicate seed",
            len(provenance.get("duplicate_seed_studies") or []),
        ),
        ("studies shorter than their peers", provenance.get("short_studies", 0)),
        (
            "studies without a finite value",
            provenance.get("studies_without_a_finite_value", 0),
        ),
    ):
        if count:
            print(f"warning: {count} {label}")
    print(f"wrote {', '.join(str(args.out / name) for name in written)}")


if __name__ == "__main__":
    main()
