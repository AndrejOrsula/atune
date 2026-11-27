"""Grow an open range from ``[0, 10]`` toward the optimum ``x = 100``, capped at 200.

One worker and a fixed seed keep growth reproducible. The parity block matches
``examples/rust/open_range.rs``, including the growth trajectory.
"""

import atune

STUDY = "open-range"
SEED = 7
TRIALS = 120
SAMPLER = "Tpe"


# --8<-- [start:objective]
def objective_value(x: float) -> float:
    """Minimised at ``x = 100`` — far above the seed range's ceiling."""
    d = x - 100.0
    return d * d


# --8<-- [end:objective]


# --8<-- [start:parity]
def print_parity_block(best: atune.FrozenTrial, value: float) -> None:
    """Print the ``atune-parity/1`` block read by the parity check."""
    print("atune-parity/1")
    print(f"study: {STUDY}")
    print(f"seed: {SEED}")
    print(f"trials: {TRIALS}")
    print(f"sampler: {SAMPLER}")
    print(f"best.number: {best.number}")
    print(f"best.value: {value!r}")
    x_dist = best.distributions.get("x")
    if x_dist is not None and "high" in x_dist:
        print(f"live.high: {x_dist['high']!r}")
    for name in sorted(best.params):
        print(f"best.param.{name}: {best.params[name]!r}")


# --8<-- [end:parity]


def main() -> None:
    # --8<-- [start:study]
    # TPE concentrates promising trials near a wrong bound (see the Rust twin).
    study = atune.create_study(name=STUDY, seed=SEED, sampler=atune.samplers.Tpe())

    def objective(trial: atune.Trial) -> float:
        # The first call IS the declaration: seed [0, 10], upward only,
        # never past 200. The returned value may exceed the seed.
        x = trial.suggest_open_float("x", 0.0, 10.0, sides="up", limit=(None, 200.0))
        return objective_value(x)

    study.optimize(objective, n_trials=TRIALS)
    # --8<-- [end:study]

    best = study.best_trial
    assert best is not None, "no trial completed"
    value = best.value
    assert value is not None, "the best trial has no objective value"

    print(f"{TRIALS} trials, seed {SEED} (optimum: 0 at x = 100, seeded [0, 10])")
    print(f"best trial #{best.number}: f = {value:.6f}")
    for name, param in best.params.items():
        print(f"  {name} = {param}")

    print_parity_block(best, value)


if __name__ == "__main__":
    main()
