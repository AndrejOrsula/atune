"""Stop a study, reopen it from a file, and prove the resume was exact.

A study lives in storage, not in a handle. Point one at a journal file and it
survives the process that created it: a later handle re-reads the file, continues
the trial numbering, restores whatever state the sampler and scheduler persisted,
and carries on. That is what makes a long study survivable — a lost machine costs
the trials in flight, not the study.

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python examples/python/resume.py

What it checks, and why that is the interesting part
----------------------------------------------------

"Resume works" is easy to demonstrate and easy to get subtly wrong: a resumed
study that quietly restarts its seed, or renumbers its trials, still *looks* like
it worked. So this example runs the same study **twice** — ``SEGMENT`` +
``SEGMENT`` trials across two handles on a journal file, and ``TRIALS`` trials in
one uninterrupted in-memory handle — and requires the two to agree on the best
trial's number, its value **and every parameter, bit for bit**. If the
interruption changed anything at all, this example raises, and both
``pytest examples/python`` and ``cargo dev check-parity`` redden with it.

``atune.load_study`` is the whole of the reopen from the caller's side. It takes
the storage spec and nothing that the study already records: the direction, the
seed, the metric names and the multi-seed protocol come back **out of the file**,
so a resumed study cannot silently disagree with the one it continues. The
``name`` is a check rather than a lookup, because one storage spec holds exactly
one study.

The parity block
----------------

``examples/rust/resume.rs`` is this same program in Rust, and both versions end by
printing the same ``atune-parity/1`` block. ``cargo dev check-parity`` runs both
and compares the two blocks field by field, floats **bit for bit**.

The compared fields are the **resumed** study's, which puts the whole reopen path
upstream of every one of them. The objective is a plain quadratic — no
transcendental, so nothing here depends on the platform's libm.

The journal file
----------------

It goes in the platform temporary directory, not the working directory: an example
that writes a study file next to itself leaves the repository dirty and, worse,
resumes *that* file on its next run. The path is removed before the run as well as
after it, so a crashed run cannot poison the next one.
"""

import os
import shutil
import tempfile

import atune

#: The study's name, which is also the parity block's ``study`` field.
STUDY = "resume"

#: How many trials the study runs in total.
TRIALS = 40

#: How many of them the first handle runs before the study is put down.
SEGMENT = 20

#: The seed that makes both runs reproducible.
SEED = 42

#: The sampler this study runs under, for the parity block.
#:
#: Written out rather than queried: creating the study *without* a ``sampler``
#: argument is what selects the default ``Random``, and a sampler handle exposes
#: no name for a printer to ask for.
SAMPLER = "Random"


# --8<-- [start:objective]
def bowl(x: float, y: float) -> float:
    """A 2-D quadratic bowl, minimised at the origin.

    Deliberately dull: this example is about storage, so the objective is the
    least interesting thing in it. It is also *pure*, which is what lets the
    resumed run be compared against an uninterrupted one.
    """
    return x * x + y * y


def objective(trial: atune.Trial) -> float:
    """Suggests both parameters and evaluates them."""
    x = trial.suggest_float("x", -5.0, 5.0)
    y = trial.suggest_float("y", -5.0, 5.0)
    return bowl(x, y)


# --8<-- [end:objective]


# --8<-- [start:resume]
def run_in_two_halves(path: str) -> atune.FrozenTrial:
    """Runs the study in two halves, with the handle dropped in between.

    The second handle knows only the file. Everything else — the seed, the
    direction, the declared space, the seed protocol, the trial numbering, and any
    state the sampler or scheduler persisted — comes back out of storage, which is
    why a resumed study cannot silently disagree with the one it continues.
    """
    # First handle: create the study in the journal file and spend half the
    # budget. Dropping it at the end of this scope is the "interruption" — a
    # crashed worker, a pre-empted spot instance, a laptop closing.
    study = atune.create_study(
        direction="minimize", storage=path, name=STUDY, seed=SEED
    )
    study.optimize(objective, n_trials=SEGMENT)
    expect_count(study, SEGMENT, "the first handle")
    del study

    # Second handle: `load_study` on the same path. `n_trials` counts the trials
    # this call runs, so the study reaches TRIALS in total.
    study = atune.load_study(path, name=STUDY)
    study.optimize(objective, n_trials=TRIALS - SEGMENT)
    expect_count(study, TRIALS, "the resumed handle")

    # The numbering continued rather than restarting: trial `SEGMENT` is the first
    # one the second handle ran, and it exists exactly once.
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
    """Runs the same study once, in memory, as the control."""
    study = atune.create_study(direction="minimize", name=STUDY, seed=SEED)
    study.optimize(objective, n_trials=TRIALS)
    best = study.best_trial
    if best is None:
        msg = "the control study has no best trial"
        raise AssertionError(msg)
    return best


def expect_count(study: atune.Study, expected: int, whose: str) -> None:
    """Raises unless the study holds exactly ``expected`` trials."""
    count = len(study.trials)
    if count != expected:
        msg = f"{whose} left {count} trials in the study, not {expected}"
        raise AssertionError(msg)


# --8<-- [start:check]
def require_identical(resumed: atune.FrozenTrial, control: atune.FrozenTrial) -> None:
    """Raises unless two trials are the same answer, to the bit.

    Values and parameters are compared through ``float.hex()``, not with ``==``:
    two numbers that print identically can still differ in the last place, and
    "the resumed run agrees to six decimals" is not the claim being made. It is
    the same comparison the Rust arm makes with ``f64::to_bits``.
    """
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
    """``True`` when two parameter values are identical — floats by their bits."""
    if isinstance(left, float) and isinstance(right, float):
        return left.hex() == right.hex()
    return left == right


# --8<-- [end:check]


def value_of(trial: atune.FrozenTrial) -> float:
    """A trial's single objective value, or an error naming it."""
    value = trial.value
    if value is None:
        msg = f"trial #{trial.number} has no objective value"
        raise AssertionError(msg)
    return value


def journal_path() -> str:
    """Where the journal file lives: the temporary directory, keyed by process id
    so two concurrent runs cannot share one."""
    return os.path.join(
        tempfile.gettempdir(), f"atune-example-resume-py-{os.getpid()}.atj"
    )


def remove_journal(path: str) -> None:
    """Deletes a journal after its last handle closed: the head, then its
    ``.d/`` extent directory and its optional ``.snapshot`` cache. A part that
    is not there is the normal case."""
    for part in (path, path + ".snapshot"):
        try:
            os.remove(part)
        except FileNotFoundError:
            pass
    shutil.rmtree(path + ".d", ignore_errors=True)


def print_parity_block(best: atune.FrozenTrial, value: float) -> None:
    """Prints the ``atune-parity/1`` block.

    The last thing this program writes, and the only part ``cargo dev
    check-parity`` reads. One ``key: value`` per line, one space after the colon,
    the fixed keys first and the ``best.param.*`` lines last — **sorted here, by
    name**, rather than left to the iteration order of whatever map holds the
    parameters.

    ``best`` is the **resumed** study's best trial. Floats print with ``repr``,
    which is shortest-round-trip: the text parses back to the same bits on the
    other side.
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


def main() -> None:
    """Runs the study in two halves, checks the resume, prints the result."""
    path = journal_path()
    # Before, not only after: a crashed earlier run must not be resumed by this
    # one. `missing_ok` because "it was not there" is the normal case.
    remove_journal(path)

    try:
        resumed = run_in_two_halves(path)
        size = os.path.getsize(path)
    finally:
        # Removed whether or not the run succeeded, so a failure does not leave a
        # study file behind for the next run to resume.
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

    # Last, always: the comparator starts at the header line and ignores
    # everything a reader-friendly example prints above it.
    print_parity_block(resumed, value)


if __name__ == "__main__":
    main()
