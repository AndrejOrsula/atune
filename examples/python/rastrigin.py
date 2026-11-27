"""Tune the 2-D Rastrigin function, which has many local minima.

From the checkout, with a virtual environment active, run::

    maturin develop --release -m crates/atune_py/Cargo.toml
    python examples/python/rastrigin.py

Stateless samplers derive trial ``n`` from ``(seed, n, space)``, independent of
worker count. Run ``cargo dev check-parity`` to compare ``best.number``,
``best.value``, and ``best.param.*`` across Rust and Python, bit for bit.

Parity
------

Rust and Python use the same unfused ``x * x + c`` expression and add from left
to right. Python before 3.13 has no ``math.fma``, and floating-point addition
is not associative.

``cos`` can vary by platform, so run both examples on the same machine.
``cargo dev check-parity`` compares trial numbers, values, and parameters bit
for bit.
"""

import math
from collections.abc import Sequence

import atune

STUDY = "rastrigin"
TRIALS = 256
JOBS = 4
SEED = 42
#: The study uses the default Random sampler.
SAMPLER = "Random"
#: Match Rust's ``std::f64::consts::TAU``.
TAU = math.tau


# --8<-- [start:objective]
def rastrigin(xs: Sequence[float]) -> float:
    """Rastrigin objective: ``f(x) = 10n + Σ xᵢ² − 10·cos(2π·xᵢ)``."""
    total = 0.0
    for x in xs:
        total = total + 10.0 + (x * x - 10.0 * math.cos(TAU * x))
    return total


# --8<-- [end:objective]


def objective(trial: atune.Trial) -> float:
    x = trial.suggest_float("x", -5.12, 5.12)
    y = trial.suggest_float("y", -5.12, 5.12)
    return rastrigin([x, y])


# --8<-- [start:parity]
def print_parity_block(best: atune.FrozenTrial, value: float) -> None:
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

    # The parity check reads this block through the end of output.
    print_parity_block(best, value)


if __name__ == "__main__":
    main()
