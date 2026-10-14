#!/usr/bin/env bash
# atune's kurobako benchmark suite.
#
# Runs every atune sampler arm and an Optuna reference arm through Optuna's own
# benchmark harness (kurobako) on a spread of standard problems, and writes the
# raw results plus kurobako's report.
#
# This is the reproduction script for the committed benchmark summary. It is
# off the shipped crate path: nothing in the compiled surface depends on it.
# Scheduled and manually dispatched benchmark CI runs it when kurobako and the
# Optuna Python environment are available; run it locally when samplers change.
#
# Requirements:
#   - `kurobako` on PATH. The committed historical summary does not record the
#     native harness version. Set `KUROBAKO_PIN` when a run has an explicit
#     expected harness pin; otherwise the script records the installed version
#     without asserting an unavailable historical value.
#   - a release build of atune-solver (this script builds it)
#   - optional: a Python with `optuna`, `kurobako` and `cmaes` for the
#     reference arm — pass its interpreter as $PYTHON. Without it the suite
#     still runs, with the Optuna arms dropped and a note in the output.
#
# Usage:
#   BUDGET=100 REPEATS=20 PYTHON=/path/to/venv/bin/python ./run_suite.sh out/
#
# Optional switches (both off by default, which runs exactly the default arms):
#   OPTIN_ARMS=1     also run the opt-in arms: atune sampler configurations
#                    other than the defaults (`atune-solver --opt-in` and
#                    `--opt-out`, including the `-legacy` arms that run each
#                    sampler's earlier default) and their Optuna counterparts. GP_COST_BUDGET=<units> replaces
#                    DEFAULT_GP_COST_BUDGET in `atune-auto-cost`; the default
#                    only binds past ~256 trials.
#   ARMS_ONLY=globs  keep only the arms whose name matches one of these
#                    comma- or space-separated shell globs (e.g. '*tpe*');
#                    `kurobako-random`, the aggregate's baseline, is always kept.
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
OPTIN_ARMS=${OPTIN_ARMS:-0}
ARMS_ONLY=${ARMS_ONLY:-}
GP_COST_BUDGET=${GP_COST_BUDGET:-}

# Snapshot the source tree before the default output directory is created. This
# keeps generated files from turning an otherwise clean source tree into a dirty
# benchmark claim. `summarize.py` receives the same snapshot as an override for
# its environment provenance.
if SOURCE_GIT_SHA=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null); then
    :
else
    SOURCE_GIT_SHA=""
fi
if SOURCE_GIT_STATUS=$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null); then
    SOURCE_GIT_STATUS_AVAILABLE=true
else
    SOURCE_GIT_STATUS_AVAILABLE=false
fi
if [[ -z "$SOURCE_GIT_SHA" || "$SOURCE_GIT_STATUS_AVAILABLE" != true ]]; then
    SOURCE_GIT_DIRTY=unknown
elif [[ -n "$SOURCE_GIT_STATUS" ]]; then
    SOURCE_GIT_DIRTY=true
else
    SOURCE_GIT_DIRTY=false
fi

mkdir -p "$OUT"

command -v kurobako >/dev/null || { echo "kurobako not on PATH"; exit 1; }
KUROBAKO_PIN=${KUROBAKO_PIN:-}
kurobako_version=$(kurobako --version | awk '{print $2}')
echo "kurobako: $kurobako_version"
if [[ -n "$KUROBAKO_PIN" && "$kurobako_version" != "$KUROBAKO_PIN" ]]; then
    echo "WARNING: requested kurobako pin is $KUROBAKO_PIN; this is $kurobako_version." >&2
    echo "         the numbers are not directly comparable." >&2
fi

if [[ -z "$SOLVER" ]]; then
    echo "building atune-solver (release)..."
    cargo build --locked --manifest-path "$REPO_ROOT/Cargo.toml" -p atune_bench --bin atune-solver --release >/dev/null
    SOLVER=$(cargo metadata --locked --manifest-path "$REPO_ROOT/Cargo.toml" --format-version 1 --no-deps \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/atune-solver
fi
[[ -x "$SOLVER" ]] || { echo "atune-solver not executable at $SOLVER"; exit 1; }
echo "solver:   $SOLVER"

# --- solver arms ------------------------------------------------------------
#
# `--` before the program path is required: kurobako's own argument parser would
# otherwise claim the solver's flags.
solvers=()
arm_patterns=()
[[ -n "$ARMS_ONLY" ]] && IFS=', ' read -r -a arm_patterns <<< "$ARMS_ONLY"
arm_selected () { # arm name
    [[ ${#arm_patterns[@]} -eq 0 ]] && return 0
    local pattern
    for pattern in "${arm_patterns[@]}"; do
        # shellcheck disable=SC2053 # the right-hand side is a glob on purpose
        [[ "$1" == $pattern ]] && return 0
    done
    return 1
}
add_atune () { # label, sampler flag value, extra atune-solver flags...
    arm_selected "atune-$1" || return 0
    solvers+=("$(kurobako solver --name "atune-$1" command -- "$SOLVER" --sampler "$2" --budget "$BUDGET" "${@:3}")")
}
add_atune random random
add_atune sobol  sobol
add_atune tpe    tpe
add_atune gp     gp
add_atune cmaes  cmaes
add_atune auto   auto

# Opt-in arms, each named for the Optuna arm it pairs with below. The default
# arms above run each sampler's defaults (plan: TPE's six parity settings,
# schema-order QMC, GP-EI's Optuna search, CMA-ES's Optuna initialization);
# `--opt-out` switches a default off, so arms named before those defaults keep
# their meaning and the `-legacy` arms run the earlier defaults. Only
# single-objective, sequential settings apply to a kurobako study.
if [[ "$OPTIN_ARMS" == 1 ]]; then
    tpe_promoted=(log-scoring multivariate discrete-kernels linear-split optuna-bandwidth sharpening)
    tpe_only () { # label, the promoted TPE settings to keep on...
        local label=$1 keep setting wanted out=()
        shift
        for setting in "${tpe_promoted[@]}"; do
            keep=0
            for wanted in "$@"; do [[ "$setting" == "$wanted" ]] && keep=1; done
            [[ $keep == 1 ]] || out+=(--opt-out "$setting")
        done
        add_atune "$label" tpe ${out[@]+"${out[@]}"}
    }
    tpe_only tpe-legacy
    tpe_only tpe-optin log-scoring multivariate discrete-kernels
    tpe_only tpe-multivariate multivariate
    tpe_only tpe-linear linear-split
    tpe_only tpe-optin-linear log-scoring multivariate discrete-kernels linear-split
    tpe_only tpe-optuna log-scoring multivariate discrete-kernels linear-split optuna-bandwidth
    # The same sampler as atune-tpe, kept so earlier results compare by name.
    tpe_only tpe-sharpen "${tpe_promoted[@]}"
    add_atune sobol-legacy     sobol --opt-out schema-order
    add_atune sobol-scrambled  sobol --opt-in scramble
    add_atune halton           sobol --opt-in halton
    add_atune gp-legacy        gp --opt-out optuna-search
    add_atune gp-ard           gp --opt-in ard
    add_atune cmaes-legacy     cmaes --opt-out optuna-init
    add_atune cmaes-active     cmaes --opt-in active
    add_atune cmaes-separable  cmaes --opt-in separable
    add_atune cmaes-margin     cmaes --opt-in margin
    if [[ -n "$GP_COST_BUDGET" ]]; then
        add_atune auto-cost auto --gp-cost-budget "$GP_COST_BUDGET"
    else
        add_atune auto-cost auto --opt-in gp-cost-budget
    fi
fi

# kurobako's own uniform-random solver: a third-party baseline that shares none
# of atune's code, so a bug in atune's Random arm cannot hide the comparison.
solvers+=("$(kurobako solver --name kurobako-random random)")

optuna_note="the Optuna reference arms were SKIPPED (no usable Python given)"
if [[ -n "$PYTHON" ]] && "$PYTHON" -c "import optuna, kurobako" 2>/dev/null; then
    bridge="$REPO_ROOT/crates/atune_bench/bench/optuna_solver.py"
    add_optuna () { # label, Optuna sampler class, extra bridge flags...
        arm_selected "optuna-$1" || return 0
        solvers+=("$(kurobako solver --name "optuna-$1" command -- "$PYTHON" "$bridge" --sampler "$2" "${@:3}")")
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
    if [[ "$OPTIN_ARMS" == 1 ]]; then
        # Each counterpart is probed first (the class exists, takes these
        # keywords, and its extra packages import: `cmaes`, or `torch` and
        # `scipy` for GPSampler), and dropped with a note rather than failing
        # the suite.
        add_optuna_probed () { # label, Optuna sampler class, JSON keywords
            arm_selected "optuna-$1" || return 0
            if "$PYTHON" "$bridge" --sampler "$2" --sampler-kwargs "$3" --probe 2>/dev/null; then
                add_optuna "$1" "$2" --sampler-kwargs "$3"
            else
                echo "note:     optuna-$1 SKIPPED ($2 with $3 is unusable in $PYTHON)"
            fi
        }
        # Optuna 5's TPESampler defaults to `multivariate=None`, which means
        # multivariate for a single objective, so `optuna-tpe` above is already
        # multivariate there; both settings are pinned here so each pairing
        # holds on any Optuna version.
        add_optuna_probed tpe-multivariate TPESampler   '{"multivariate": true}'
        add_optuna_probed tpe-independent  TPESampler   '{"multivariate": false}'
        add_optuna_probed qmc-scrambled    QMCSampler   '{"scramble": true}'
        add_optuna_probed qmc-halton       QMCSampler   '{"qmc_type": "halton"}'
        add_optuna_probed gp               GPSampler    '{}'
        add_optuna_probed cmaes-separable  CmaEsSampler '{"use_separable_cma": true}'
        add_optuna_probed cmaes-margin     CmaEsSampler '{"with_margin": true}'
    fi
fi
echo "arms:     ${#solvers[@]} ($optuna_note)"

# (the preflight below runs the whole arm × problem matrix before the real run)

# --- problems ---------------------------------------------------------------
#
# The sigopt/evalset collection ships inside kurobako, so the suite needs no
# downloaded dataset and is reproducible anywhere. The spread is deliberate:
# convex/separable (sphere), multimodal (ackley, rastrigin, weierstrass,
# six-hump-camel, styblinski-tang), ill-conditioned valleys (rosenbrock-log),
# and the two classic BO benchmarks (branin02, hartmann6), at 2-11 dimensions.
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
# record of a sampler that declines to pretend. `atune-cmaes-margin` stays:
# CMA-ES with Margin adapts integer axes, which is what it is for.
problems_discrete=(
    "$(kurobako problem sigopt --dim 6 --int=0 --int=1 --int=2 --int=3 --int=4 --int=5 sphere)"
)
needs_continuous_axis=("atune-cmaes" "atune-cmaes-active" "atune-cmaes-separable")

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
# repeats, and the immutable environment snapshot) is read out of the run
# itself, so joining these two halves by hand is how a page ends up captioned
# with argparse defaults instead of what ran. The run date and measured commit
# are the two facts the records cannot carry, so the script is the one place
# they are stamped (a dirty worktree is marked, because numbers from an
# uncommitted tree cannot be traced to a commit alone).
RUN_COMMIT="$SOURCE_GIT_SHA"
if [[ "$SOURCE_GIT_DIRTY" == true && -n "$RUN_COMMIT" ]]; then
    RUN_COMMIT="$RUN_COMMIT+dirty"
fi
"$(dirname "$0")/summarize.py" --result "$OUT/result.json" --out "${ARTIFACTS:-$OUT}" \
    --kurobako-version "$kurobako_version" --run-date "$(date -I)" --commit "$RUN_COMMIT" \
    --repo-root "$REPO_ROOT" --python "$PYTHON" \
    --source-git-sha "$SOURCE_GIT_SHA" --source-git-dirty "$SOURCE_GIT_DIRTY"

echo "done:"
echo "  $OUT/result.json  ($(du -h "$OUT/result.json" | cut -f1))"
echo "  $OUT/report.md    (kurobako's own report)"
echo "  $OUT/run.err      (kurobako + Optuna diagnostics)"
echo "  ${ARTIFACTS:-$OUT}/{summary.json,benchmark.html}"
