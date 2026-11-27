"""Tune error and capacity, then inspect the Pareto front.

From the checkout, with a virtual environment active, run::

    maturin develop --release -m crates/atune_py/Cargo.toml
    python examples/python/multiobjective.py

Parity
------

``cargo dev check-parity`` compares Rust and Python fields bit for bit. The
block sorts ``best.value.<metric>`` keys and reports the lowest-error front
member, breaking ties by trial number. It prints but does not compare the full
front; NSGA-II's population and ranking still determine the selected member.

Objectives
----------

``cost`` is ``width * depth``. ``error`` falls with capacity and rises as the
learning rate moves from its optimum, leaving 9 of 48 trials on this run's
front. Integer ``depth`` checks formatting across languages.
"""

import atune

STUDY = "multiobjective"
TRIALS = 48
#: NSGA-II uses prior generations; keep parity runs serial.
JOBS = 1
SEED = 42
SAMPLER = "Nsga2"
#: Keep below TRIALS so the population can breed.
POPULATION = 16
METRICS = ["error", "cost"]
LR_STAR = 0.1


# --8<-- [start:objective]
def objective(trial: atune.Trial) -> list[float]:
    """Return ``[error, cost]``; a poor learning rate wastes capacity."""
    width = trial.suggest_float("width", 1.0, 64.0)
    depth = trial.suggest_int("depth", 1, 8)
    lr = trial.suggest_float("lr", 0.001, 1.0)

    capacity = width * float(depth)
    off = lr - LR_STAR
    error = 1.0 / (1.0 + capacity) + off * off
    return [error, capacity]


# --8<-- [end:objective]


# --8<-- [start:parity]
def print_parity_block(best: atune.FrozenTrial, values: list[float]) -> None:
    print("atune-parity/1")
    print(f"study: {STUDY}")
    print(f"seed: {SEED}")
    print(f"trials: {TRIALS}")
    print(f"sampler: {SAMPLER}")
    print(f"best.number: {best.number}")
    for name, value in sorted(zip(METRICS, values, strict=True)):
        print(f"best.value.{name}: {value!r}")

    params = best.params
    for name in sorted(params):
        print(f"best.param.{name}: {params[name]!r}")


# --8<-- [end:parity]


def rank_key(trial: atune.FrozenTrial) -> tuple[float, int]:
    values = trial.values
    assert values is not None, "a front member has an objective vector"
    return (values[0], trial.number)


def main() -> None:
    # --8<-- [start:study]
    study = atune.create_study(
        direction=["minimize", "minimize"],
        metric_names=METRICS,
        sampler=atune.samplers.Nsga2(population_size=POPULATION),
        seed=SEED,
        name=STUDY,
    )
    study.optimize(objective, n_trials=TRIALS, n_jobs=JOBS)

    # Keep non-dominated configurations on both objectives.
    front = sorted(study.pareto_front(), key=lambda trial: trial.number)
    # --8<-- [end:study]

    assert front, "a completed multi-objective study has a non-empty front"

    print(f"{TRIALS} trials, sampler {SAMPLER} (population {POPULATION}), seed {SEED}")
    print(f"pareto front: {len(front)} of {TRIALS} trials")
    for trial in front:
        values = trial.values
        assert values is not None, "a front member has an objective vector"
        params = trial.params
        print(
            f"  #{trial.number:2d} error {values[0]:.6f}  cost {values[1]:8.3f}"
            f"   width {params['width']:.3f}  depth {params['depth']}"
            f"  lr {params['lr']:.4f}"
        )

    # The parity block reports lowest error, ties by trial number.
    best = min(front, key=rank_key)
    values = best.values
    assert values is not None, "a front member has an objective vector"
    print(f"lowest-error member: #{best.number}")

    # The parity check reads this block through the end of output.
    print_parity_block(best, values)


if __name__ == "__main__":
    main()
