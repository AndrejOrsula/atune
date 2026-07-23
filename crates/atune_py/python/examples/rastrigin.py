"""Tune the 2-D Rastrigin function with atune.

Build and install the wheel first, e.g. from `crates/atune_py`::

    maturin develop --release

then run::

    python python/examples/rastrigin.py
"""

import math

import atune


def objective(trial: "atune.Trial") -> float:
    x = trial.suggest_float("x", -5.12, 5.12)
    y = trial.suggest_float("y", -5.12, 5.12)

    def bowl(v: float) -> float:
        return v * v - 10.0 * math.cos(2.0 * math.pi * v)

    return 20.0 + bowl(x) + bowl(y)


def main() -> None:
    study = atune.create_study(
        direction="minimize",
        sampler=atune.samplers.Tpe(seed=7),
        seed=42,
    )
    study.optimize(objective, n_trials=200, n_jobs=4)

    best = study.best_trial
    assert best is not None
    print(f"best value : {best.value:.6f}")
    print(f"best params: {best.params}")


if __name__ == "__main__":
    main()
