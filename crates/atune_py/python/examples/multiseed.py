"""Multi-seed evaluation and a held-out re-evaluation.

RL configurations overfit their tuning seeds. atune makes the fix first-class:
``n_seeds`` tune replicates per trial and ``n_test_seeds`` disjoint held-out
seeds, aggregated (here with the interquartile mean, robust to a lucky seed).
``Study.reevaluate`` re-ranks the best trials on the held-out seeds — the
test-ranked best can differ from the tune-ranked best, which is the overfitting
signal.

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python python/examples/multiseed.py
"""

import random

import atune


def objective(trial: "atune.Trial") -> float:
    # A quadratic bowl plus seed noise: the noise is what a single-seed tuner
    # can overfit, and what the held-out re-evaluation exposes.
    x = trial.suggest_float("x", -5.0, 5.0)
    noise = random.gauss(0.0, 0.5)
    return (x - 0.7) ** 2 + noise


def main() -> None:
    study = atune.create_study(
        direction="minimize",
        n_seeds=3,
        n_test_seeds=2,
        aggregate="iqm",
        seed=42,
    )
    study.optimize(objective, n_trials=60)

    best = study.best_trial
    assert best is not None
    print(f"tune-ranked best : trial {best.number}, value {best.value:.4f}")

    # Re-rank the top 10 tune-ranked trials on the disjoint test seeds.
    report = study.reevaluate(objective, top_k=10)
    print(f"direction        : {report.direction}")
    print(f"test-ranked best : trial {report.best}")
    print("overfit gaps (tune -> test):")
    for entry in report.entries:
        print(
            f"  trial {entry.number}: tune {entry.tune_value:+.4f}"
            f"  test {entry.test_value:+.4f}  gap {entry.overfit_gap:+.4f}"
        )


if __name__ == "__main__":
    main()
