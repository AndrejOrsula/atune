"""Prune weak trials early with a scheduler.

A scheduler decides the fate of a running trial from its intermediate reports.
Here an ASHA pruner — asynchronous successive halving over a 1..27 resource
ladder, reduction factor 3 — stops trials that fall behind at a rung. The
objective simply lets ``atune.Pruned`` propagate out of ``report``, and atune
records the trial as ``pruned`` with its last intermediate as its objective
value.

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python examples/python/pruning.py

The parity block
----------------

``examples/rust/pruning.rs`` is this same program in Rust, and both versions end
by printing the same ``atune-parity/1`` block — the trial number, the objective
value and every parameter, at full precision. ``cargo dev check-parity`` runs
both and compares the two blocks field by field, floats **bit for bit**.

The block carries the best trial rather than the prune count, and it still
covers the pruner: TPE fits its model to the trials it can see, **pruned ones
included**, so every prune decision changes the history the sampler learns from
and therefore changes which configuration this study ends up preferring. Move a
rung and the block moves.

Three things this pair had to settle, and none of them is visible in the
objective:

* **One worker, not four.** TPE and ASHA are *history-dependent*: TPE fits a
  density ratio to the trials that have finished, and ASHA compares a trial to
  the others that reached its rung. With four workers, *which* trials those are
  at any moment is up to the thread scheduler — so a four-worker run is
  replayable but not reproducible, and measurably so: set ``JOBS = 4`` below and
  three runs report 38, 41 and 37 pruned trials out of 60. atune's unconditional
  "trial *n* is a pure function of the seed" promise belongs to the stateless
  samplers (``Random``, ``Grid``, ``Qmc``); a history-dependent sampler promises
  single-worker determinism plus replay, and says so in its own documentation. A
  pruning example is therefore a one-worker example.
* **The learning curve falls as the resource grows.** A pruned trial's
  objective *is* its last intermediate, so a curve that rose with the step would
  make pruning a reward — a trial stopped at step 1 would record a smaller
  number than one that ran to step 27 and would then win the study. The curve
  here is a loss decaying towards a floor set by ``x``, which is the shape a real
  learning curve has, so a pruned trial records a *worse* value than a survivor
  and the sampler learns what the pruner was telling it.
* **The step is converted to float losslessly.** The Rust arm writes
  ``f64::from(step)`` on a ``u32`` rather than ``step as f64`` on a ``u64``: the
  first is a widening conversion that cannot round, the second is a cast that
  can. Python's ``float(step)`` is the same widening, so both arms divide by
  exactly the same number.
"""

import atune

#: The study's name, which is also the parity block's ``study`` field.
STUDY = "pruning"

#: How many configurations to evaluate.
TRIALS = 60

#: How many of them to evaluate at a time — see the module docstring.
JOBS = 1

#: The seed that makes this run reproducible.
SEED = 42

#: The sampler this study runs under, for the parity block.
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
    """The loss of configuration ``x`` after ``step`` resource units.

    ``x + LATE_PENALTY / step`` — decaying towards ``x``, so more resource is
    always better and a pruned trial records a *worse* number than a survivor
    (see the module docstring). ``float(step)`` is a lossless widening, matching
    the Rust arm's ``f64::from(step)``.
    """
    return x + LATE_PENALTY / float(step)


def objective(trial: atune.Trial) -> float:
    """Trains one configuration, reporting its loss at every step."""
    x = trial.suggest_float("x", LOW, HIGH)
    for step in range(MIN_RESOURCE, MAX_RESOURCE + 1):
        # `report` raises `atune.Pruned` when the scheduler prunes; letting it
        # propagate is the idiomatic path. The trial is then recorded `pruned`
        # and keeps the intermediate it last reported — which is why the curve
        # has to *fall* (see the module docstring).
        trial.report(learning_curve(x, step), step)
    # A trial that survives the ladder is worth its converged loss.
    return learning_curve(x, MAX_RESOURCE)


# --8<-- [end:objective]


# --8<-- [start:parity]
def print_parity_block(best: atune.FrozenTrial, value: float) -> None:
    """Prints the ``atune-parity/1`` block.

    The last thing this program writes, and the only part ``cargo dev
    check-parity`` reads. One ``key: value`` per line, one space after the colon,
    the fixed keys first and the ``best.param.*`` lines last — **sorted here, by
    name**, rather than left to the iteration order of whatever map holds the
    parameters.

    Floats print with ``repr``, which is shortest-round-trip: the text parses
    back to the same bits on the other side.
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
