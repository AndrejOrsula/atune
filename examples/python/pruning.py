"""Stop weak trials at rungs 1, 3, and 9 on a 1..27 ladder (factor 3).

``report`` raises ``atune.Pruned`` when a trial stops. The last report becomes
its value.

From the checkout, with a virtual environment active, run::

    maturin develop --release -m crates/atune_py/Cargo.toml
    python examples/python/pruning.py

Parity
------

``cargo dev check-parity`` compares this example with
``examples/rust/pruning.rs``, including float bits. TPE learns from pruned
trials, so rung decisions can change the best trial.

Pruning and parity details:

* **One worker** makes TPE/ASHA decisions reproducible; multi-worker runs can
  vary with thread scheduling.
* **Falling loss** keeps an early report from looking better than a completed
  trial, since the last report becomes a pruned trial's value.
* ``float(step)`` and ``f64::from(step)`` represent this integer identically.
"""

import atune

#: Study name printed in the parity block.
STUDY = "pruning"

TRIALS = 60

#: How many of them to evaluate at a time — see the module docstring.
JOBS = 1

SEED = 42

SAMPLER = "Tpe"

#: The bottom of the ASHA ladder: the first rung, in resource units.
MIN_RESOURCE = 1

#: The top of the ladder — a trial that reaches it has run to completion.
MAX_RESOURCE = 27

#: How much of each rung survives it: the top ``1 / REDUCTION_FACTOR``.
REDUCTION_FACTOR = 3

#: The bottom of the one hyperparameter's range.
LOW = 0.0

#: The top of it. A large ``x`` is a configuration whose loss plateaus high — the
#: kind a pruner should stop early.
HIGH = 10.0

#: How far a surviving trial's loss still has to fall at step 1.
#:
#: The whole curve is ``x + LATE_PENALTY / step``: a loss that starts
#: ``LATE_PENALTY`` above its floor and decays towards ``x``, the floor this
#: configuration is capable of.
LATE_PENALTY = 8.0


# --8<-- [start:objective]
def learning_curve(x: float, step: int) -> float:
    """Return the loss after ``step`` units; it decays toward ``x``."""
    return x + LATE_PENALTY / float(step)


def objective(trial: atune.Trial) -> float:
    x = trial.suggest_float("x", LOW, HIGH)
    for step in range(MIN_RESOURCE, MAX_RESOURCE + 1):
        # Let `atune.Pruned` propagate; a pruned trial keeps its last report.
        trial.report(learning_curve(x, step), step)
    # A trial that survives the ladder is worth its converged loss.
    return learning_curve(x, MAX_RESOURCE)


# --8<-- [end:objective]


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
        # Successive halving over a 1..27 ladder: rungs at 1, 3 and 9.
        scheduler=atune.schedulers.Asha(
            MIN_RESOURCE,
            MAX_RESOURCE,
            reduction_factor=REDUCTION_FACTOR,
        ),
        sampler=atune.samplers.Tpe(),
        seed=SEED,
        name=STUDY,
    )
    study.optimize(objective, n_trials=TRIALS, n_jobs=JOBS)
    # --8<-- [end:study]

    # --8<-- [start:counts]
    states = [trial.state for trial in study.trials]
    n_pruned = sum(1 for state in states if state == "pruned")
    n_complete = sum(1 for state in states if state == "complete")
    # --8<-- [end:counts]
    best = study.best_trial
    assert best is not None, "a completed study has a best trial"
    value = best.value
    assert value is not None, "a single-objective best trial has a value"

    print(f"trials     : {len(states)} ({n_complete} complete, {n_pruned} pruned)")
    print(
        f"ladder     : {MIN_RESOURCE}..{MAX_RESOURCE}, "
        f"reduction factor {REDUCTION_FACTOR}"
    )
    print(f"best trial : #{best.number}, loss {value:.6f}")
    for name, param in sorted(best.params.items()):
        print(f"  {name} = {param}")

    # The parity check reads this block through the end of output.
    print_parity_block(best, value)


if __name__ == "__main__":
    main()
