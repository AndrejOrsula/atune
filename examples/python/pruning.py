"""Prune weak trials with ASHA.

ASHA compares reports at rungs 1, 3 and 9 on a 1..27 ladder (reduction factor
3). ``report`` raises ``atune.Pruned`` when a trial is stopped; atune records
the last report as the pruned trial's value.

From the checkout, with a virtual environment active, run::

    maturin develop --release -m crates/atune_py/Cargo.toml
    python examples/python/pruning.py

The parity block
----------------

``examples/rust/pruning.rs`` is the Rust twin. ``cargo dev check-parity``
compares their ``atune-parity/1`` blocks field by field, including float bits.
The block reports the best trial, not the prune count. TPE learns from pruned
trials too, so changing a rung can change the best trial.

Three things this pair had to settle, and none of them is visible in the
objective:

* **One worker.** TPE and ASHA depend on completion history, which varies with
  thread scheduling. Use ``JOBS = 1`` for deterministic parity; multi-worker
  runs remain replayable but are not reproducible.
* **Falling loss.** atune records a pruned trial's last report as its value, so
  loss must decrease with resource; otherwise pruning could reward stopping
  early.
* **Lossless step conversion.** Python's ``float(step)`` matches Rust's
  ``f64::from(step)`` so both arms divide by the same value.
"""

import atune

#: The study's name, which is also the parity block's ``study`` field.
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
    """Trains one configuration, reporting its loss at every step."""
    x = trial.suggest_float("x", LOW, HIGH)
    for step in range(MIN_RESOURCE, MAX_RESOURCE + 1):
        # Let `atune.Pruned` propagate; a pruned trial keeps its last report.
        trial.report(learning_curve(x, step), step)
    # A trial that survives the ladder is worth its converged loss.
    return learning_curve(x, MAX_RESOURCE)


# --8<-- [end:objective]


# --8<-- [start:parity]
def print_parity_block(best: atune.FrozenTrial, value: float) -> None:
    """Prints the parity block."""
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
    """Runs the study and prints what the pruner did."""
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

    # Last, always: the comparator starts at the header line and ignores
    # everything a reader-friendly example prints above it.
    print_parity_block(best, value)


if __name__ == "__main__":
    main()
