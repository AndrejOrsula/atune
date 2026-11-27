"""PBT copies a strong trial's settings to a weaker trial.

Every ``INTERVAL`` units, it copies a top trial's parameters and checkpoint to
a weaker one, then changes scalar parameters. The best may be a fork.

From a checkout with the virtual environment active::

    maturin develop --release -m crates/atune_py/Cargo.toml
    python examples/python/pbt.py

The parity block
----------------

``examples/rust/pbt.rs`` is the Rust version. ``cargo dev check-parity`` compares
their parity fields, including float bits. The block omits lineage.

PBT implementation details
--------------------------

* **One worker** keeps history-dependent decisions deterministic.
* **Checkpoints** store references. ``repr(loss)`` round-trips the loss exactly;
  roots start cold and forks warm.
* **Learning curve:** loss decays toward a learning-rate-dependent floor. Eight
  steps at ``DECAY = 0.6`` leave 1.7% of the initial gap, letting a warm fork
  beat a cold trial with the same rate.
"""

import atune

#: Study name printed in the parity block.
STUDY = "pbt"

#: Total configurations, including forks.
TRIALS = 24

#: Concurrent workers; one keeps decisions repeatable.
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

    # The parity check reads this block through the end of output.
    print_parity_block(best, value)


if __name__ == "__main__":
    main()
