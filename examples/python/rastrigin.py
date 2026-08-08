"""Tune the 2-D Rastrigin function with atune.

Rastrigin is the standard multimodal benchmark: a quadratic bowl with a cosine
ripple laid over it, minimised at the origin with ``f(0, 0) = 0`` and littered
with local minima that a hill climber falls into. Random search does not solve
it; it does get close enough to show that the loop works.

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python examples/python/rastrigin.py

The seed is fixed, so the printed best trial is the same on every run and on any
number of workers: for the stateless samplers the parameters of trial number *n*
are a pure function of ``(study seed, n, space)``.

The parity block
----------------

``examples/rust/rastrigin.rs`` is this same program in Rust, and both versions
end by printing the same ``atune-parity/1`` block — the trial number, the
objective value and every parameter, at full precision. ``cargo dev
check-parity`` runs both and compares the two blocks field by field, floats
**bit for bit**. "The same seed gives the same answer in both languages" is
therefore a test, not a claim in a README.

Two things about the arithmetic follow from that, and neither is obvious from
reading the objective:

* **No fused multiply-add.** ``x.mul_add(x, c)`` is the spelling a Rust author
  reaches for, and it is a *different computation* from ``x * x + c``: the fused
  instruction rounds once where the separate multiply and add round twice.
  Python has no ``math.fma`` before 3.13, so this arm could not spell the fused
  form at all — the Rust arm therefore spells the unfused one. The two happen to
  agree at these inputs, but that is a property of these numbers rather than of
  the expression, so neither arm leans on it.
* **The sum is grouped left to right in both arms**, ``(total + 10.0) + …``.
  Floating-point addition is not associative, so the grouping is part of the
  answer and not a matter of taste. That is why the loop below assigns instead
  of using ``+=``, which would group the other way.

``cos`` is still the platform's libm, which is not required to be correctly
rounded, so the two arms are compared **on one machine**.
"""

import math
from collections.abc import Sequence

import atune

#: The study's name, which is also the parity block's ``study`` field.
STUDY = "rastrigin"

#: How many configurations to evaluate.
TRIALS = 256

#: How many of them to evaluate at a time.
JOBS = 4

#: The seed that makes this run reproducible.
SEED = 42

#: The sampler this study runs under, for the parity block.
#:
#: Written out rather than queried: creating the study *without* a ``sampler``
#: argument is what selects the default ``Random``, and a sampler handle exposes
#: no name for a printer to ask for.
SAMPLER = "Random"

#: 2π — the same ``float`` the Rust arm gets from ``std::f64::consts::TAU``.
TAU = math.tau


# --8<-- [start:objective]
def rastrigin(xs: Sequence[float]) -> float:
    """The Rastrigin function, ``f(x) = 10n + Σ xᵢ² − 10·cos(2π·xᵢ)``.

    The ``10n`` term is folded in per dimension, and the accumulation is spelled
    out rather than written ``total += …`` so that it groups exactly as the Rust
    arm's ``fold`` does (see the module docstring).
    """
    total = 0.0
    for x in xs:
        total = total + 10.0 + (x * x - 10.0 * math.cos(TAU * x))
    return total


# --8<-- [end:objective]


def objective(trial: atune.Trial) -> float:
    """Evaluates one configuration."""
    x = trial.suggest_float("x", -5.12, 5.12)
    y = trial.suggest_float("y", -5.12, 5.12)
    return rastrigin([x, y])


# --8<-- [start:parity]
def print_parity_block(best: atune.FrozenTrial, value: float) -> None:
    """Prints the ``atune-parity/1`` block.

    The last thing this program writes, and the only part ``cargo dev
    check-parity`` reads. One ``key: value`` per line, one space after the colon,
    the fixed keys first and the ``best.param.*`` lines last — **sorted here, by
    name**, rather than left to the iteration order of whatever map holds the
    parameters. The block's contract is the printer's job.

    Floats print with ``repr``, which is shortest-round-trip: the text parses
    back to the same bits on the other side. A precision-limited format like
    ``:.6f`` would throw the comparison away, which is why the human-readable
    summary above the block is *not* what the gate reads.
    """
    print("atune-parity/1")
    print(f"study: {STUDY}")
    print(f"seed: {SEED}")
    print(f"trials: {TRIALS}")
    print(f"sampler: {SAMPLER}")
    print(f"best.number: {best.number}")
    print(f"best.value: {value!r}")

    params = best.params
    for name in sorted(params):
        print(f"best.param.{name}: {params[name]!r}")


# --8<-- [end:parity]


def main() -> None:
    """Runs the study and prints its result."""
    # --8<-- [start:study]
    study = atune.create_study(
        direction="minimize",
        seed=SEED,
        name=STUDY,
    )
    study.optimize(objective, n_trials=TRIALS, n_jobs=JOBS)
    # --8<-- [end:study]

    best = study.best_trial
    assert best is not None, "a completed study has a best trial"
    value = best.value
    assert value is not None, "a single-objective best trial has a value"

    print(f"{TRIALS} trials on {JOBS} workers, seed {SEED} (minimum: 0 at x = y = 0)")
    print(f"best trial #{best.number}: f = {value:.6f}")
    for name, param in sorted(best.params.items()):
        print(f"  {name} = {param}")

    # Last, always: the comparator starts at the header line and ignores
    # everything a reader-friendly example prints above it.
    print_parity_block(best, value)


if __name__ == "__main__":
    main()
