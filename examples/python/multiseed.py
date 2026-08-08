"""Multi-seed evaluation and a held-out re-evaluation.

RL configurations overfit their tuning seeds. atune makes the fix first-class:
``n_seeds`` tune replicates per trial and ``n_test_seeds`` disjoint held-out
seeds, aggregated (here with the interquartile mean, robust to a lucky seed).
``Study.reevaluate`` re-ranks the best trials on the held-out seeds — and the
test-ranked best can differ from the tune-ranked best, which *is* the
overfitting signal.

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python examples/python/multiseed.py

The parity block
----------------

``examples/rust/multiseed.rs`` is this same program in Rust, and both versions
end by printing the same ``atune-parity/1`` block. ``cargo dev check-parity``
runs both and compares the two blocks field by field, floats **bit for bit**.

``best.*`` here is the **test-ranked** best — the study's honest answer, not the
tune-ranked one. That is deliberate: it puts the whole protocol upstream of
every compared field. To print those three lines a run has to fan each trial
into three tune replicates under the protocol's seeds, aggregate them with the
interquartile mean, rank the trials on that aggregate to pick the top ten,
re-evaluate each of those under two disjoint test seeds, aggregate again and
re-rank. A change anywhere in that chain moves the block. The tune-ranked best
and the per-configuration overfit gaps are printed above the block, where a
reader can see them and the comparator ignores them.

Making the two arms agree took two changes to the objective, and both are worth
reading before writing your own:

* **The seed noise is derived arithmetically from the seed atune hands you**, not
  drawn from a language RNG. ``random.gauss`` is unreproducible in *this*
  language (it draws from a process-global Mersenne Twister that nothing here
  seeds) and unreproducible in the other one (Rust has no Mersenne Twister in
  ``std``, and no two libraries agree on how to turn one into a Gaussian). So the
  noise is a SplitMix64 finalizer over ``trial.replicate_seed`` and a division by
  2^53 — exact integer arithmetic and one exact division, spelled identically in
  both arms.
* **The noise has to interact with the configuration**, or the example shows
  nothing. Under the default ``pairing="paired"`` the tune seeds are *common
  across trials* (common random numbers, the variance reduction that makes small
  fans useful), so noise that depended on the seed alone would add the **same**
  offset to every trial's aggregate: every overfit gap identical, and the test
  ranking a copy of the tune ranking. Here each seed shifts the *location* of the
  bowl's minimum instead — every seed's environment has its own optimum, which is
  what an RL seed actually does — so a configuration can fit the tune seeds and
  miss the held-out ones.
"""

import atune

#: The study's name, which is also the parity block's ``study`` field.
STUDY = "multiseed"

#: How many configurations to evaluate.
TRIALS = 60

#: How many of them to evaluate at a time.
JOBS = 1

#: The seed that makes this run reproducible — every derived seed comes from it.
SEED = 42

#: The sampler this study runs under, for the parity block.
SAMPLER = "Random"

#: Tune replicates per trial: the fan the sampler's objective is aggregated over.
TUNE_SEEDS = 3

#: Disjoint held-out seeds, used only by ``reevaluate``.
TEST_SEEDS = 2

#: How the replicates of one trial become one number.
AGGREGATE = "iqm"

#: How many tune-ranked trials are re-evaluated on the held-out seeds.
TOP_K = 10

#: Where the bowl's minimum sits before any seed shifts it.
TARGET = 0.7

#: The width of the per-seed shift of that minimum: each seed's optimum lands in
#: ``TARGET ± SHIFT_SPREAD / 2``.
#:
#: Deliberately wide. A narrow spread would let one configuration be best on
#: every seed, and this example would then have nothing to show; at this width
#: the held-out seeds disagree with the tune ranking, which is the phenomenon.
SHIFT_SPREAD = 2.0

#: 2^64 - 1, for the wrapping arithmetic Python's unbounded ints need.
MASK64 = (1 << 64) - 1

#: 2^53, the number of representable ``float`` fractions in ``[0, 1)``.
TWO_POW_53 = 9007199254740992.0


# --8<-- [start:objective]
def seed_shift(seed: int) -> float:
    """Where this seed puts the bowl's minimum, relative to ``TARGET``.

    A SplitMix64 finalizer over ``seed``, its top 53 bits divided by 2^53 to give
    a fraction in ``[0, 1)``, mapped onto ``±SHIFT_SPREAD / 2``. Every step is
    exact — wrapping 64-bit integer arithmetic, then one division by a power of
    two — so the Rust arm's ``u64`` version produces the same bits rather than
    approximately the same number. The ``& MASK64`` masks are what make Python's
    unbounded integers wrap the way ``u64`` does.
    """
    z = (seed + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z ^= z >> 31
    unit = (z >> 11) / TWO_POW_53
    return SHIFT_SPREAD * (unit - 0.5)


def objective(trial: atune.Trial) -> float:
    """Evaluates one replicate of one configuration.

    ``replicate_seed`` is the seed *this replicate* must run under — common
    across trials inside a fan, disjoint from the test seeds. A reproducible
    objective takes all of its randomness from it and none from ambient entropy.
    """
    x = trial.suggest_float("x", -5.0, 5.0)
    distance = x - TARGET - seed_shift(trial.replicate_seed)
    return distance * distance


# --8<-- [end:objective]


# --8<-- [start:parity]
def print_parity_block(best: atune.FrozenTrial, value: float) -> None:
    """Prints the ``atune-parity/1`` block.

    The last thing this program writes, and the only part ``cargo dev
    check-parity`` reads. One ``key: value`` per line, one space after the colon,
    the fixed keys first and the ``best.param.*`` lines last — **sorted here, by
    name**, rather than left to the iteration order of whatever map holds the
    parameters.

    ``best`` is the test-ranked trial and ``value`` its **test** aggregate (see
    the module docstring). Floats print with ``repr``, which is
    shortest-round-trip: the text parses back to the same bits on the other side.
    """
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
    """Runs the study, re-evaluates its best trials, prints both rankings."""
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

    # Re-rank the top tune-ranked trials on the disjoint test seeds.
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

    # The honest answer: the test-ranked trial, and its test aggregate.
    best = next(trial for trial in study.trials if trial.number == report.best)
    value = next(
        entry.test_value for entry in report.entries if entry.number == report.best
    )

    # Last, always: the comparator starts at the header line and ignores
    # everything a reader-friendly example prints above it.
    print_parity_block(best, value)


if __name__ == "__main__":
    main()
