"""Population-based training: a scheduler that forks the winners.

PBT is the first scheduler with **fork rights**. Every ``INTERVAL`` resource
units each reporting trial is ranked against the population; an underperformer
*exploits* a top performer — copying its parameters **and its checkpoint** — and
*explores* by perturbing the copied scalar hyperparameters up or down. The result
is a genealogy rather than a flat list of trials, and the study's best answer is
usually a fork of a fork.

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python examples/python/pbt.py

The parity block
----------------

``examples/rust/pbt.rs`` is this same program in Rust, and both versions end by
printing the same ``atune-parity/1`` block. ``cargo dev check-parity`` runs both
and compares the two blocks field by field, floats **bit for bit**.

The block cannot carry the genealogy — its key set is fixed — but it does not
have to: the best trial of this study *is* a second-generation fork, so
``best.number``, ``best.value`` and ``best.param.lr`` only exist because the
population mechanism ran. They are downstream of the ranking, of the
perturbation draw, of the checkpoint round trip and of the warm restart. Change
any of those and the block moves. The tree itself is printed above the block,
where a reader can see it and the comparator ignores it.

What this example had to get right, and what it says about writing your own
------------------------------------------------------------------------------

* **One worker.** PBT ranks the population it can see at ask time, so under four
  workers *which* trials are finished when a decision is taken is up to the
  thread scheduler. Like every history-dependent seam, PBT is single-worker
  deterministic and replayable, not pre-determined — and a parity example must
  therefore run one worker.
* **The checkpoint is a reference, and this example uses a real one.** atune
  stores the *string* an objective hands to ``record_checkpoint`` and never the
  bytes behind it — a run directory, an artifact id, an S3 key. Here the training
  state is one number (the loss), so the reference *is* that number, written with
  ``repr`` and read back with ``float``: shortest-round-trip, so the child
  resumes from exactly the parent's bits. A child that finds no reference starts
  cold from ``INITIAL_LOSS``. Both paths are exercised in one run — the roots
  start cold, the forks warm.
* **The curve falls with the resource.** A loss that rose would make the
  scheduler's job meaningless and would invert every ranking it takes. Here the
  loss converges geometrically toward a floor set by the learning rate, which is
  the shape a real training curve has: the floor is what a configuration is
  *capable* of, and the decay is how fast it gets there.
* **Exploit only pays because the warm start is real.** The segment is short
  enough (8 steps at ``DECAY = 0.6``, so 1.7% of the initial gap survives it)
  that a child inheriting a parent's loss ends measurably below a cold trial with
  the same learning rate. If the segment were long, every trial would reach its
  floor regardless of where it started, and the example would show forking
  without showing why forking helps.
"""

import atune

#: The study's name, which is also the parity block's ``study`` field.
STUDY = "pbt"

#: How many configurations to evaluate — fork children included, since a fork is
#: an ordinary trial that happens to have a parent.
TRIALS = 24

#: How many of them to evaluate at a time — see the module docstring.
JOBS = 1

#: The seed that makes this run reproducible.
SEED = 42

#: The sampler this study runs under, for the parity block.
SAMPLER = "Random"

#: The learning rate's bounds. A fork's perturbation is clamped back into them,
#: so a child never leaves the search space.
LR_LOW = 0.001
LR_HIGH = 1.0

#: The learning rate this problem is best at.
LR_STAR = 0.1

#: How often the scheduler ranks the population, in resource units.
INTERVAL = 2

#: How much resource one trial gets — four PBT decision points per trial.
STEPS = 8

#: The loss a cold trial starts from.
INITIAL_LOSS = 1.0

#: What fraction of the remaining gap survives one step.
DECAY = 0.6

#: The best floor any configuration can reach.
FLOOR_MIN = 0.01

#: How fast the floor rises as the learning rate leaves ``LR_STAR``.
FLOOR_SLOPE = 0.5


# --8<-- [start:objective]
def floor_for(lr: float) -> float:
    """The loss this learning rate converges to — what it is *capable* of.

    A quadratic bowl around ``LR_STAR``: exactly ``FLOOR_MIN`` at the optimum and
    worse either side of it. Pure arithmetic, in the same order as the Rust arm,
    so both arms compute the same bits.
    """
    off = lr - LR_STAR
    return FLOOR_MIN + FLOOR_SLOPE * (off * off)


def objective(trial: atune.Trial) -> float:
    """Trains one segment, warm-starting from the parent's checkpoint if any."""
    lr = trial.suggest_float("lr", LR_LOW, LR_HIGH)

    # The exploit half of PBT: a fork child inherits its parent's checkpoint
    # reference. atune stored the string, not the state — here the state is one
    # number, so the string is `repr(loss)` and `float` recovers its exact bits.
    reference = trial.parent_checkpoint
    loss = INITIAL_LOSS if reference is None else float(reference)

    floor = floor_for(lr)
    for step in range(1, STEPS + 1):
        loss = floor + (loss - floor) * DECAY
        if step % INTERVAL == 0:
            # Checkpoint *before* reporting: `report` is the scheduler's decision
            # point, and a fork decided there copies the reference recorded here.
            trial.record_checkpoint(step, repr(loss))
            trial.report(loss, step)
    return loss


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
    """Runs the population and prints the genealogy it produced."""
    # --8<-- [start:study]
    study = atune.create_study(
        direction="minimize",
        # Rank every INTERVAL units; Jaderberg defaults for the rest (the bottom
        # 20% exploit a random member of the top 20%, perturbing by 0.8 / 1.2).
        scheduler=atune.schedulers.Pbt(INTERVAL),
        seed=SEED,
        name=STUDY,
    )
    study.optimize(objective, n_trials=TRIALS, n_jobs=JOBS)

    # The genealogy, rebuilt from storage: who forked from whom, and with what
    # perturbation. PBT persists no scheduler state — the tree *is* the record.
    lineage = study.lineage()
    # --8<-- [end:study]

    forks = [node for node in lineage if node.is_fork]
    best = study.best_trial
    assert best is not None, "a completed study has a best trial"
    value = best.value
    assert value is not None, "a single-objective best trial has a value"

    print(f"{TRIALS} trials, {len(forks)} of them forks, {STEPS} steps each")
    print(f"interval   : {INTERVAL} (so {STEPS // INTERVAL} decision points per trial)")
    print("genealogy  :")
    for node in lineage:
        parent = "root" if node.parent is None else f"fork of #{node.parent}"
        print(f"  #{node.number:2d} {parent:<12} loss {node.value:.6f}")
    print(f"best trial : #{best.number}, loss {value:.6f}")
    for name, param in sorted(best.params.items()):
        print(f"  {name} = {param}")

    # Last, always: the comparator starts at the header line and ignores
    # everything a reader-friendly example prints above it.
    print_parity_block(best, value)


if __name__ == "__main__":
    main()
