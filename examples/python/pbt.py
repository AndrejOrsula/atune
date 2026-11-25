"""Population-based training (PBT) forks strong trials into the population.

Every ``INTERVAL`` resource units, PBT ranks reporting trials, copies a top
trial's parameters and checkpoint to an underperformer, then perturbs its scalar
parameters. This creates a genealogy; the best trial may be a fork.

From the checkout, with a virtual environment active, run::

    maturin develop --release -m crates/atune_py/Cargo.toml
    python examples/python/pbt.py

The parity block
----------------

``examples/rust/pbt.rs`` is the Rust twin. ``cargo dev check-parity`` compares
their ``atune-parity/1`` blocks field by field, including float bits. The fixed
block omits lineage, printed above it; its best-trial fields still depend on
ranking, perturbation, checkpoint round trips and warm restarts.

What this example had to get right, and what it says about writing your own
------------------------------------------------------------------------------

* **One worker.** PBT decisions depend on which trials have finished at ask
  time. One worker makes this history-dependent study deterministic.
* **Checkpoint references.** atune stores the string passed to
  ``record_checkpoint``, not the referenced state. Here ``repr(loss)`` and
  ``float`` round-trip the loss exactly; roots start cold and forks warm.
* **Falling loss.** Loss decays toward a learning-rate-dependent floor, so
  trials that run longer improve.
* **Short segments.** The eight-step segment preserves enough of the warm start
  for a fork to beat a cold trial with the same learning rate.
"""

import atune

#: The study's name, which is also the parity block's ``study`` field.
STUDY = "pbt"

#: How many configurations to evaluate — fork children included, since a fork is
#: an ordinary trial that happens to have a parent.
TRIALS = 24

#: How many of them to evaluate at a time — see the module docstring.
JOBS = 1

SEED = 42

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
    """Return the loss floor for this learning rate."""
    off = lr - LR_STAR
    return FLOOR_MIN + FLOOR_SLOPE * (off * off)


def objective(trial: atune.Trial) -> float:
    """Trains one segment, warm-starting from the parent's checkpoint if any."""
    lr = trial.suggest_float("lr", LR_LOW, LR_HIGH)

    # A fork inherits its parent's checkpoint reference: here, `repr(loss)`.
    reference = trial.parent_checkpoint
    loss = INITIAL_LOSS if reference is None else float(reference)

    floor = floor_for(lr)
    for step in range(1, STEPS + 1):
        loss = floor + (loss - floor) * DECAY
        if step % INTERVAL == 0:
            # Record the checkpoint before the report that triggers the decision.
            trial.record_checkpoint(step, repr(loss))
            trial.report(loss, step)
    return loss


# --8<-- [end:objective]


# --8<-- [start:parity]
def print_parity_block(best: atune.FrozenTrial, value: float) -> None:
    """Prints the parity block."""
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
        # Rank every INTERVAL units; use Jaderberg's defaults for selection and
        # perturbation.
        scheduler=atune.schedulers.Pbt(INTERVAL),
        seed=SEED,
        name=STUDY,
    )
    study.optimize(objective, n_trials=TRIALS, n_jobs=JOBS)

    # Rebuild lineage from storage; it is PBT's persisted record.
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
