"""An open search range that grows to find an optimum the seed excluded.

The guess is ``[0, 10]``; the true optimum sits at ``x = 100``. Declaring the
range open (upward, capped at 200) lets the study report and fix the bad
guess while it runs. Single worker on purpose: with one worker and a fixed
seed an open study is fully reproducible, and this program ends by printing
the same ``atune-parity/1`` block as its Rust twin
(``examples/rust/open_range.rs``), growth trajectory included.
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
    """Prints the ``atune-parity/1`` block — the only part the gate reads."""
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
    # TPE, not the default Random: a learning sampler is what
    # concentrates the best trials against a wrong bound (see the Rust twin).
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
