"""Two objectives at once: a Pareto front, not a winner.

A multi-objective study optimises a *vector*. Nothing in it is "the best trial":
the answer is the **Pareto front** — the set of configurations no other
configuration beats on every objective at once. Here a model is tuned for two
objectives that genuinely conflict, error and cost, with NSGA-II doing the
ranking and the crowding-distance spread.

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python examples/python/multiobjective.py

The parity block
----------------

``examples/rust/multiobjective.rs`` is this same program in Rust, and both
versions end by printing the same ``atune-parity/1`` block. ``cargo dev
check-parity`` runs both and compares the two blocks field by field, floats
**bit for bit**.

A multi-objective block prints ``best.value.<metric-name>`` in place of
``best.value``, sorted by metric name — so this one carries ``best.value.cost``
and ``best.value.error``. Two things follow, and the second is a real limit
rather than a preference:

* **The block needs one trial, and a front has no single best.** This example
  prints the front's **lowest-error member**, ties broken by trial number: a
  defensible answer ("the most accurate configuration nobody beats outright") and
  a deterministic one. It is *a* point on the front, chosen by the example, and
  the whole front is printed above the block.
* **The front itself is not compared.** The block's key set is fixed, so its size
  and its members cannot be spelled in it, and an invented key would be compared
  as *text* — where Rust and Python spell the same float differently (``1e-7``
  against ``1e-07``) and a true run would go red. The comparison therefore covers
  one member of the front rather than the front. What saves this from being
  cosmetic is that the member is *selected* by the front: NSGA-II's population,
  its non-domination ranking and the dominance filter all run upstream of the
  three numbers that get compared. The front's size is printed and eyeballed, not
  gated.

The objectives
--------------

``cost`` is capacity, ``width * depth`` — nothing else. ``error`` falls with
capacity *and* rises with a badly chosen learning rate. That second term is what
makes the front interesting: without it every trial would trade error against
cost along one curve and **nothing would ever be dominated** — measured, an
earlier version of this example put all 48 trials on the front, which is a
Pareto front the way a list is a tree. With it, a trial with the same capacity
but a worse learning rate is dominated outright, and the front is 9 of 48.

``depth`` is an integer parameter, and it is the reason this pair is worth
running: it is the first example whose parity block carries a non-float
parameter, so it checks that ``5`` and ``5`` agree where ``5.0`` and ``5`` would
not.
"""

import atune

#: The study's name, which is also the parity block's ``study`` field.
STUDY = "multiobjective"

#: How many configurations to evaluate.
TRIALS = 48

#: How many of them to evaluate at a time. NSGA-II is history-dependent — it
#: breeds the next generation from the ranked population it can see — so a
#: parity example runs one worker.
JOBS = 1

#: The seed that makes this run reproducible.
SEED = 42

#: The sampler this study runs under, for the parity block.
SAMPLER = "Nsga2"

#: The generation size. Smaller than the default 50 on purpose: a population that
#: never fills cannot breed, and 48 trials would not fill 50.
POPULATION = 16

#: The objectives, in the order the objective function returns them.
METRICS = ["error", "cost"]

#: The learning rate the error term is best at.
LR_STAR = 0.1


# --8<-- [start:objective]
def objective(trial: atune.Trial) -> list[float]:
    """Evaluates one configuration, returning ``[error, cost]``.

    Capacity buys accuracy and costs money; the learning rate buys accuracy for
    free. A configuration that wastes its capacity on a bad learning rate is
    dominated by one that does not, which is what gives the front a shape.
    """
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
    """Prints the ``atune-parity/1`` block, in its multi-objective form.

    ``best.value.<metric>`` in place of ``best.value``, **sorted here by metric
    name** exactly as the parameters are sorted by parameter name: the block's
    order is the printer's job, not the study's.

    Floats print with ``repr``, which is shortest-round-trip. An integer
    parameter prints as an integer — ``repr(5)`` is ``5``, and the Rust arm's
    ``ParamValue::I64`` prints the same, where a float-formatted ``5.0`` would
    not match.
    """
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
    """Orders front members by error, ties by trial number.

    A named function rather than a lambda because ``values`` is optional on a
    ``FrozenTrial`` — an unfinished trial has none — and the check belongs
    somewhere a type checker can see it.
    """
    values = trial.values
    assert values is not None, "a front member has an objective vector"
    return (values[0], trial.number)


def main() -> None:
    """Runs the study and prints the whole front, then one member of it."""
    # --8<-- [start:study]
    study = atune.create_study(
        direction=["minimize", "minimize"],
        metric_names=METRICS,
        sampler=atune.samplers.Nsga2(population_size=POPULATION),
        seed=SEED,
        name=STUDY,
    )
    study.optimize(objective, n_trials=TRIALS, n_jobs=JOBS)

    # The answer: every configuration nothing else beats on both objectives.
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

    # A front has no single best, so the block reports the one this example
    # names: lowest error, ties by trial number.
    best = min(front, key=rank_key)
    values = best.values
    assert values is not None, "a front member has an objective vector"
    print(f"lowest-error member: #{best.number}")

    # Last, always: the comparator starts at the header line and ignores
    # everything a reader-friendly example prints above it.
    print_parity_block(best, values)


if __name__ == "__main__":
    main()
