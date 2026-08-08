#!/usr/bin/env bash
# atune's kurobako benchmark suite.
#
# Runs every atune sampler arm and an Optuna reference arm through Optuna's own
# benchmark harness (kurobako) on a spread of standard problems, and writes the
# raw results plus kurobako's report.
#
# This is the reproduction script for the numbers in `bench/RESULTS.md`. It is
# off the shipped path: nothing in the crate's compiled surface depends on it,
# and CI does not run it (kurobako is an external binary and the Optuna arm
# needs a Python environment). Run it by hand when the samplers change.
#
# Requirements:
#   - `kurobako` on PATH. Install the version the committed results were produced
#     with: `cargo install kurobako --version 0.2.10 --locked`. The script warns
#     but does not stop if another version is found — kurobako's own scheduling,
#     seeding and problem definitions are part of the measurement, so a different
#     harness version is a different experiment.
#   - a release build of atune-solver (this script builds it)
#   - optional: a Python with `optuna`, `kurobako` and `cmaes` for the
#     reference arm — pass its interpreter as $PYTHON. Without it the suite
#     still runs, with the Optuna arms dropped and a note in the output.
#
# Usage:
#   BUDGET=100 REPEATS=20 PYTHON=/path/to/venv/bin/python ./run_suite.sh out/
#
set -euo pipefail

OUT=${1:-$(pwd)/kurobako-out}
BUDGET=${BUDGET:-100}
REPEATS=${REPEATS:-20}
# A fixed seed makes the whole suite reproducible: kurobako derives each study's
# seed from it, and every solver arm of a given (problem, repeat) therefore sees
# the same seed — the comparison is paired, not just averaged.
SEED=${SEED:-20260725}
PARALLELISM=${PARALLELISM:-$(nproc)}
PYTHON=${PYTHON:-}
REPO_ROOT=${REPO_ROOT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
SOLVER=${SOLVER:-}

mkdir -p "$OUT"

command -v kurobako >/dev/null || { echo "kurobako not on PATH"; exit 1; }
KUROBAKO_PIN=${KUROBAKO_PIN:-0.2.10}
kurobako_version=$(kurobako --version | awk '{print $2}')
echo "kurobako: $kurobako_version"
if [[ "$kurobako_version" != "$KUROBAKO_PIN" ]]; then
    echo "WARNING: the committed results were produced with kurobako $KUROBAKO_PIN;" >&2
    echo "         this is $kurobako_version, so the numbers are not comparable." >&2
fi

if [[ -z "$SOLVER" ]]; then
    echo "building atune-solver (release)..."
    cargo build --manifest-path "$REPO_ROOT/Cargo.toml" -p atune_bench --bin atune-solver --release >/dev/null
    SOLVER=$(cargo metadata --manifest-path "$REPO_ROOT/Cargo.toml" --format-version 1 --no-deps \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/atune-solver
fi
[[ -x "$SOLVER" ]] || { echo "atune-solver not executable at $SOLVER"; exit 1; }
echo "solver:   $SOLVER"

# --- solver arms ------------------------------------------------------------
#
# `--` before the program path is required: kurobako's own argument parser would
# otherwise claim the solver's flags.
solvers=()
add_atune () { # label, sampler flag value
    solvers+=("$(kurobako solver --name "atune-$1" command -- "$SOLVER" --sampler "$2" --budget "$BUDGET")")
}
add_atune random random
add_atune sobol  sobol
add_atune tpe    tpe
add_atune gp     gp
add_atune cmaes  cmaes
add_atune auto   auto

# kurobako's own uniform-random solver: a third-party baseline that shares none
# of atune's code, so a bug in atune's Random arm cannot hide the comparison.
solvers+=("$(kurobako solver --name kurobako-random random)")

optuna_note="the Optuna reference arms were SKIPPED (no usable Python given)"
if [[ -n "$PYTHON" ]] && "$PYTHON" -c "import optuna, kurobako" 2>/dev/null; then
    bridge="$REPO_ROOT/crates/atune_bench/bench/optuna_solver.py"
    add_optuna () { # label, Optuna sampler class
        solvers+=("$(kurobako solver --name "optuna-$1" command -- "$PYTHON" "$bridge" --sampler "$2")")
    }
    add_optuna random RandomSampler
    add_optuna qmc    QMCSampler
    add_optuna tpe    TPESampler
    # CmaEsSampler needs the `cmaes` package; drop the arm rather than fail the
    # suite if it is missing.
    if "$PYTHON" -c "import cmaes" 2>/dev/null; then
        add_optuna cmaes CmaEsSampler
    fi
    optuna_note="Optuna $("$PYTHON" -c 'import optuna;print(optuna.__version__)') reference arms included"
fi
echo "arms:     ${#solvers[@]} ($optuna_note)"

# (the preflight below runs the whole arm × problem matrix before the real run)

# --- problems ---------------------------------------------------------------
#
# The sigopt/evalset collection ships inside kurobako, so the suite needs no
# downloaded dataset and is reproducible anywhere. The spread is deliberate:
# convex/separable (sphere), multimodal (ackley, rastrigin, weierstrass),
# ill-conditioned valleys (rosenbrock-log), and the two classic BO benchmarks
# (branin02, hartmann6), at 2-8 dimensions.
#
# The last entry is domain-kind coverage rather than landscape coverage: a
# log-uniform problem (kurobako's `ln` wrapper). The all-integer problem lives
# in `problems_discrete` below because not every arm can run it.
#
# Note the dimensions of `rastrigin` (8) and `rosenbrock-log` (11): several
# evalset functions are only defined at one canonical dimension, and kurobako's
# problem side *asserts* when `--dim` disagrees with it — killing the run, not
# the study. Do not "simplify" these to a uniform dimension.
problems=(
    "$(kurobako problem sigopt --dim 2 sphere)"
    "$(kurobako problem sigopt --dim 8 sphere)"
    "$(kurobako problem sigopt --dim 2 ackley)"
    "$(kurobako problem sigopt --dim 6 ackley)"
    "$(kurobako problem sigopt --dim 8 rastrigin)"
    "$(kurobako problem sigopt --dim 11 rosenbrock-log)"
    "$(kurobako problem sigopt --dim 2 branin02)"
    "$(kurobako problem sigopt --dim 6 hartmann6)"
    "$(kurobako problem sigopt --dim 2 six-hump-camel)"
    "$(kurobako problem sigopt --dim 4 styblinski-tang)"
    "$(kurobako problem sigopt --dim 4 weierstrass)"
    "$(kurobako problem ln "$(kurobako problem sigopt --dim 2 ackley)")"
)

# Problems with no continuous axis at all. atune's CMA-ES *refuses* such a space
# by design — "no continuous dimension to adapt … the objective is piecewise
# constant and there is nothing to learn" — which is the right answer and not a
# failure to paper over, but kurobako has no per-cell capability negotiation, so
# an arm that refuses would abort the whole run. Those arms therefore skip this
# sub-matrix, and their absence from the integer problem's rows is the honest
# record of a sampler that declines to pretend.
problems_discrete=(
    "$(kurobako problem sigopt --dim 6 --int=0 --int=1 --int=2 --int=3 --int=4 --int=5 sphere)"
)
needs_continuous_axis=("atune-cmaes")

solvers_discrete=()
for arm in "${solvers[@]}"; do
    # The recipe's first `"name":"…"` field; kurobako emits it verbatim.
    name=$(printf '%s' "$arm" | sed -n 's/.*"name":"\([^"]*\)".*/\1/p')
    keep=yes
    for excluded in "${needs_continuous_axis[@]}"; do
        [[ "$name" == "$excluded" ]] && keep=no
    done
    [[ "$keep" == yes ]] && solvers_discrete+=("$arm")
done
echo "problems: ${#problems[@]} continuous + ${#problems_discrete[@]} discrete" \
    "(${#solvers_discrete[@]}/${#solvers[@]} arms on the discrete sub-matrix)"

# One study list, two sub-matrices. Both start from the same --seed, so a given
# repeat index means the same seed everywhere and the pairing survives the split.
make_studies () { # budget, repeats
    kurobako studies --solvers "${solvers[@]}" --problems "${problems[@]}" --budget "$1" --repeats "$2" --seed "$SEED"
    kurobako studies --solvers "${solvers_discrete[@]}" --problems "${problems_discrete[@]}" \
        --budget "$1" --repeats "$2" --seed "$SEED"
}

# --- preflight --------------------------------------------------------------
#
# `kurobako run` aborts the ENTIRE run when any single study fails, so one bad
# cell — a Python module the reference arm needs, a sampler label the solver
# does not know, a problem whose canonical dimension disagrees with its recipe —
# throws away every study that had already finished. Running the whole matrix at
# three trials first costs under a minute and turns hours of loss into an
# immediate failure. It is the same code path as the real run, so it catches
# problem-side faults as well as solver-side ones.
echo "preflight (every cell of both sub-matrices, 3 trials each)..."
if ! make_studies 3 1 2>/dev/null | kurobako run --parallelism "$PARALLELISM" >/dev/null 2>"$OUT/preflight.err"; then
    echo "PREFLIGHT FAILED — the full run would have died the same way:" >&2
    grep -vE "FutureWarning|suggest_uniform" "$OUT/preflight.err" | head -12 >&2
    exit 1
fi
rm -f "$OUT/preflight.err"

# --- run --------------------------------------------------------------------
make_studies "$BUDGET" "$REPEATS" > "$OUT/studies.json"
echo "studies:  $(wc -l < "$OUT/studies.json") (budget $BUDGET, repeats $REPEATS, seed $SEED)"

echo "running (parallelism $PARALLELISM)..."
kurobako run --parallelism "$PARALLELISM" < "$OUT/studies.json" > "$OUT/result.json" 2> "$OUT/run.err"
kurobako report < "$OUT/result.json" > "$OUT/report.md"

# Distil in the same breath: the provenance the page cites (versions, seeds,
# repeats) is read out of the run itself, so joining these two halves by hand is
# how a page ends up captioned with argparse defaults instead of what ran.
"$(dirname "$0")/summarize.py" --result "$OUT/result.json" --out "${ARTIFACTS:-$OUT}" \
    --kurobako-version "$kurobako_version"

echo "done:"
echo "  $OUT/result.json  ($(du -h "$OUT/result.json" | cut -f1))"
echo "  $OUT/report.md    (kurobako's own report)"
echo "  $OUT/run.err      (kurobako + Optuna diagnostics)"
echo "  ${ARTIFACTS:-$OUT}/{summary.json,RESULTS.md,benchmark.html}"
