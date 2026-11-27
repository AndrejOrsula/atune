"""Tune on several seeds, then rank candidates on test seeds.

From the checkout, with a virtual environment active, run::

    maturin develop --release -m crates/atune_py/Cargo.toml
    python examples/python/multiseed.py

Parity
------

``cargo dev check-parity`` compares the Rust and Python blocks bit for bit.
Three tune replicates and two disjoint test seeds use IQM; ``reevaluate`` ranks
the top ten trials on test aggregates. ``best.*`` is test-ranked.

SplitMix64 derives noise from each replicate seed; masking reproduces Rust's
wrapping ``u64`` and its top 53 bits give an exact float fraction. Each seed
shifts the bowl optimum, so configurations can fit tune seeds and miss held-out
seeds even though paired tuning seeds are shared across trials.
"""

import atune

STUDY = "multiseed"
TRIALS = 60
JOBS = 1
SEED = 42
SAMPLER = "Random"
#: Replicates used for tuning and held-out evaluation.
TUNE_SEEDS = 3
TEST_SEEDS = 2
AGGREGATE = "iqm"
TOP_K = 10
TARGET = 0.7
#: Ensure tune and held-out rankings differ in this example.
SHIFT_SPREAD = 2.0
#: Masks implement wrapping ``u64`` arithmetic.
MASK64 = (1 << 64) - 1
#: Exactly representable fractions use the top 53 bits.
TWO_POW_53 = 9007199254740992.0


# --8<-- [start:objective]
def seed_shift(seed: int) -> float:
    """Map a seed to a shift in ``±SHIFT_SPREAD / 2``.

    SplitMix64 and the top-53-bit fraction match Rust exactly. ``MASK64`` makes
    Python's unbounded integers wrap like ``u64``.
    """
    z = (seed + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z ^= z >> 31
    unit = (z >> 11) / TWO_POW_53
    return SHIFT_SPREAD * (unit - 0.5)


def objective(trial: atune.Trial) -> float:
    """Use the replicate's seed to shift its configuration's optimum."""
    x = trial.suggest_float("x", -5.0, 5.0)
    distance = x - TARGET - seed_shift(trial.replicate_seed)
    return distance * distance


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
        n_seeds=TUNE_SEEDS,
        n_test_seeds=TEST_SEEDS,
        aggregate=AGGREGATE,
        seed=SEED,
        name=STUDY,
    )
    study.optimize(objective, n_trials=TRIALS, n_jobs=JOBS)

    report = study.reevaluate(objective, top_k=TOP_K)
    # --8<-- [end:study]

    tune_best = study.best_trial
    assert tune_best is not None, "a completed study has a best trial"
    assert report.best is not None, "the re-evaluation ranked at least one trial"

    print(
        f"{TRIALS} trials, {TUNE_SEEDS} tune seeds + {TEST_SEEDS} test seeds, {AGGREGATE}"
    )
    print(f"tune-ranked best : trial {tune_best.number}, value {tune_best.value:+.6f}")
    print(f"test-ranked best : trial {report.best} ({report.direction})")
    print(f"overfit gaps (tune -> test), top {TOP_K} by tune value:")
    for entry in report.entries:
        print(
            f"  trial {entry.number:3d}: tune {entry.tune_value:+.6f}"
            f"  test {entry.test_value:+.6f}  gap {entry.overfit_gap:+.6f}"
        )

    best = next(trial for trial in study.trials if trial.number == report.best)
    value = next(
        entry.test_value for entry in report.entries if entry.number == report.best
    )

    # The parity check reads this block through the end of output.
    print_parity_block(best, value)


if __name__ == "__main__":
    main()
