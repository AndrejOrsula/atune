"""Prune weak trials early with a scheduler.

A scheduler decides the fate of a running trial from its intermediate reports.
Here an ASHA pruner stops trials that fall behind at a rung; the objective simply
lets ``atune.Pruned`` propagate out of ``report`` and atune records the trial as
``pruned`` (its last intermediate becomes its objective value).

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python python/examples/pruning.py
"""

import atune


def objective(trial: "atune.Trial") -> float:
    # A single hyperparameter whose value is the (flat) learning curve: a large
    # `x` is a consistently worse trial that a pruner should stop early.
    x = trial.suggest_float("x", 0.0, 10.0)
    value = x
    for step in range(1, 28):
        value = x * float(step)
        # `report` raises `atune.Pruned` when the scheduler prunes; letting it
        # propagate is the idiomatic path (the trial is recorded `pruned`).
        trial.report(step, value)
    return value


def main() -> None:
    study = atune.create_study(
        direction="minimize",
        # Successive halving over a 1..27 resource ladder, reduction factor 3.
        scheduler=atune.schedulers.Asha(1, 27),
        sampler=atune.samplers.Tpe(),
        seed=42,
    )
    study.optimize(objective, n_trials=60, n_jobs=4)

    states = [t.state for t in study.trials()]
    n_pruned = sum(1 for s in states if s == "pruned")
    n_complete = sum(1 for s in states if s == "complete")
    best = study.best_trial
    assert best is not None

    print(f"trials     : {len(states)} ({n_complete} complete, {n_pruned} pruned)")
    print(f"best value : {best.value:.6f}")
    print(f"best params: {best.params}")


if __name__ == "__main__":
    main()
