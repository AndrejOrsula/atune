"""Resume a journal in a second handle and compare it with an uninterrupted run.

From the checkout, with a virtual environment active, run::

    maturin develop --release -m crates/atune_py/Cargo.toml
    python examples/python/resume.py

What it checks, and why that is the interesting part
----------------------------------------------------

The example runs ``SEGMENT`` trials, reopens the journal, and runs the remaining
budget. It compares the resumed and uninterrupted best trial number, value, and
parameters bit for bit; any difference raises an assertion.

``atune.load_study`` needs only the storage path and study name. Direction, seed,
space, numbering, and persisted sampler or scheduler state come from the journal.
The name is checked, not used to select among studies: one storage spec holds one
study.

The parity block
----------------

Run ``cargo dev check-parity`` to compare the resumed study's Rust and Python
parity blocks field by field, including exact float values. The quadratic
objective avoids platform ``libm`` differences.

The journal file
----------------

The journal lives in the platform temporary directory. The example removes its
files before and after the run, so stale state cannot affect a later run and the
working tree stays clean.
"""

import os
import shutil
import tempfile

import atune

STUDY = "resume"
TRIALS = 40
SEGMENT = 20
SEED = 42
#: The study uses the default Random sampler.
SAMPLER = "Random"


# --8<-- [start:objective]
def bowl(x: float, y: float) -> float:
    """A pure quadratic bowl with its minimum at the origin."""
    return x * x + y * y


def objective(trial: atune.Trial) -> float:
    x = trial.suggest_float("x", -5.0, 5.0)
    y = trial.suggest_float("y", -5.0, 5.0)
    return bowl(x, y)


# --8<-- [end:objective]


# --8<-- [start:resume]
def run_in_two_halves(path: str) -> atune.FrozenTrial:
    """Runs half the budget, reloads the journal, and runs the remainder."""
    # Drop the first handle before reopening the journal.
    study = atune.create_study(
        direction="minimize", storage=path, name=STUDY, seed=SEED
    )
    study.optimize(objective, n_trials=SEGMENT)
    expect_count(study, SEGMENT, "the first handle")
    del study

    # Resume from storage and run the remaining budget.
    study = atune.load_study(path, name=STUDY)
    study.optimize(objective, n_trials=TRIALS - SEGMENT)
    expect_count(study, TRIALS, "the resumed handle")

    # Confirm numbering continues after reopening.
    numbers = [trial.number for trial in study.trials]
    if numbers.count(SEGMENT) != 1:
        msg = (
            f"the resumed study has no single trial #{SEGMENT}: the numbering restarted"
        )
        raise AssertionError(msg)

    best = study.best_trial
    if best is None:
        msg = "the resumed study has no best trial"
        raise AssertionError(msg)
    return best


# --8<-- [end:resume]


def run_uninterrupted() -> atune.FrozenTrial:
    study = atune.create_study(direction="minimize", name=STUDY, seed=SEED)
    study.optimize(objective, n_trials=TRIALS)
    best = study.best_trial
    if best is None:
        msg = "the control study has no best trial"
        raise AssertionError(msg)
    return best


def expect_count(study: atune.Study, expected: int, whose: str) -> None:
    count = len(study.trials)
    if count != expected:
        msg = f"{whose} left {count} trials in the study, not {expected}"
        raise AssertionError(msg)


# --8<-- [start:check]
def require_identical(resumed: atune.FrozenTrial, control: atune.FrozenTrial) -> None:
    """Require matching trial number, values, and parameter bits."""
    if resumed.number != control.number:
        msg = (
            f"the resumed study's best is #{resumed.number}, "
            f"the uninterrupted study's is #{control.number}"
        )
        raise AssertionError(msg)
    left, right = value_of(resumed), value_of(control)
    if left.hex() != right.hex():
        msg = f"best values differ: resumed {left!r} ({left.hex()}) vs uninterrupted {right!r} ({right.hex()})"
        raise AssertionError(msg)
    for name, value in resumed.params.items():
        if name not in control.params:
            msg = f"the uninterrupted study's best has no `{name}`"
            raise AssertionError(msg)
        other = control.params[name]
        if not same_bits(value, other):
            msg = (
                f"parameter `{name}` differs: resumed {value} vs uninterrupted {other}"
            )
            raise AssertionError(msg)


def same_bits(left: object, right: object) -> bool:
    """Compare floats by exact representation and other values by equality."""
    if isinstance(left, float) and isinstance(right, float):
        return left.hex() == right.hex()
    return left == right


# --8<-- [end:check]


def value_of(trial: atune.FrozenTrial) -> float:
    value = trial.value
    if value is None:
        msg = f"trial #{trial.number} has no objective value"
        raise AssertionError(msg)
    return value


def journal_path() -> str:
    return os.path.join(
        tempfile.gettempdir(), f"atune-example-resume-py-{os.getpid()}.atj"
    )


def remove_journal(path: str) -> None:
    """Remove the journal head, extents, and optional snapshot."""
    for part in (path, path + ".snapshot"):
        try:
            os.remove(part)
        except FileNotFoundError:
            pass
    shutil.rmtree(path + ".d", ignore_errors=True)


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


def main() -> None:
    path = journal_path()
    # Remove leftovers before starting this run.
    remove_journal(path)

    try:
        resumed = run_in_two_halves(path)
        size = os.path.getsize(path)
    finally:
        # Always remove the journal, even if the run fails.
        remove_journal(path)

    control = run_uninterrupted()
    require_identical(resumed, control)

    value = value_of(resumed)
    print(
        f"{TRIALS} trials, seed {SEED}: {SEGMENT} in the first handle, "
        f"{TRIALS - SEGMENT} after reopening the file"
    )
    print(f"journal     : {path} ({size} bytes, removed)")
    print(f"best trial  : #{resumed.number}, f = {value:.6f}")
    for name in sorted(resumed.params):
        print(f"  {name} = {resumed.params[name]}")
    print("uninterrupted control: identical trial, value and parameters, bit for bit")

    # The parity checker reads from this header to end of output.
    print_parity_block(resumed, value)


if __name__ == "__main__":
    main()
