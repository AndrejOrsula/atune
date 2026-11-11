"""An Optuna script running on atune after one changed import.

``docs/howto/migrate-from-optuna.md`` opens with this file: the block between
the ``script`` markers is ordinary Optuna 5 code, and the only atune-specific
line in it is the import. The checks after it confirm what the page claims —
the facade's defaults, its pruning order, its strict mode — so the page cannot
drift from the package without ``pytest examples/python`` failing.

Build and install the wheel first, e.g. from ``crates/atune_py``::

    maturin develop --release

then run::

    python examples/python/optuna_dropin.py

Optuna itself is not needed: ``atune.optuna`` runs on atune's Rust optimizer
and imports Optuna only for plots, evaluator-based importance, names the
facade forwards (``optuna.integration``), and studies that need a feature
atune lacks. This file is
Python-only (``examples/parity.toml`` records it as ``[[unpaired]]``), because
it is about one Python library's relationship to another.
"""

import math
import subprocess
import sys

# --8<-- [start:script]
import atune.optuna as optuna  # was: import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial: optuna.Trial) -> float:
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    layers = trial.suggest_int("layers", 1, 4)
    optimizer = trial.suggest_categorical("optimizer", ["adam", "sgd"])
    loss = abs(math.log10(lr) + 3) + 0.1 * layers + (optimizer == "sgd")
    for epoch in range(10):
        trial.report(loss + 1.0 / (epoch + 1), epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return loss


study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
)
study.enqueue_trial({"lr": 1e-3, "layers": 1})
study.optimize(objective, n_trials=40)

print(f"best value {study.best_value:.3f} with {study.best_params}")
pruned = study.get_trials(states=[optuna.trial.TrialState.PRUNED])
print(f"{len(pruned)} of {len(study.trials)} trials pruned")
# --8<-- [end:script]


def require(condition: object, message: str) -> None:
    """Raise ``AssertionError(message)`` unless ``condition`` holds (survives ``-O``)."""
    if not condition:
        raise AssertionError(message)


def check_script() -> str:
    """The script above ran on atune, deterministically and without Optuna."""
    # A clean interpreter: other examples in the same process may import Optuna.
    probe = "import sys, atune.optuna; assert 'optuna' not in sys.modules"
    clean = subprocess.run([sys.executable, "-I", "-c", probe], check=False)
    require(clean.returncode == 0, "importing atune.optuna imported Optuna")
    require(
        study.trials[0].params["lr"] == 1e-3, "the enqueued trial did not run first"
    )
    require(pruned, "the median pruner pruned nothing")
    rerun = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    rerun.enqueue_trial({"lr": 1e-3, "layers": 1})
    rerun.optimize(objective, n_trials=40)
    require(
        [t.params for t in rerun.trials] == [t.params for t in study.trials],
        "the same seed gave different trials",
    )
    require(
        objective(study.best_trial) == study.best_value, "best_trial did not replay"
    )
    return f"{len(study.trials)} trials, seeded rerun identical, Optuna not imported"


# --8<-- [start:differences]
def check_differences() -> str:
    """Optuna's defaults and order hold; what atune lacks is named, not guessed."""
    default = optuna.create_study()  # TPE and the median pruner, as in Optuna
    require(type(default.sampler).__name__ == "TPESampler", "default sampler")
    require(type(default.pruner).__name__ == "MedianPruner", "default pruner")

    # report() records and should_prune() decides, in Optuna's order.
    pruning = optuna.create_study(
        pruner=optuna.pruners.MedianPruner(n_startup_trials=1)
    )
    pruning.optimize(lambda t: [t.report(0.0, s) for s in range(2)] and 0.0, n_trials=2)
    trial = pruning.ask()
    trial.report(9.0, 0)  # Optuna's report never raises; neither does this one
    require(trial.should_prune(), "the pruner did not ask to prune")
    pruning.tell(trial, state=optuna.trial.TrialState.PRUNED)

    # Several open asks, "auto" resources and enqueued new choices run on atune.
    batch = [default.ask() for _ in range(3)]
    for asked in batch:
        default.tell(asked, asked.suggest_float("x", 0.0, 1.0))
    require(len(default.trials) == 3, "batch ask/tell lost a trial")
    auto = optuna.create_study(pruner=optuna.pruners.HyperbandPruner())
    auto.enqueue_trial({"optimizer": "sgd"})
    auto.optimize(objective, n_trials=12)
    require(auto.trials[0].params["optimizer"] == "sgd", "enqueued choice ignored")

    # A feature atune lacks runs on an installed Optuna, with an
    # OptunaFallbackWarning. set_fallback(False) makes it an error instead.
    optuna.set_fallback(False)
    try:
        optuna.create_study(sampler=optuna.samplers.TPESampler(gamma=lambda n: n))
    except NotImplementedError:
        refused = True
    else:
        refused = False
    finally:
        optuna.set_fallback(True)
    require(refused, "strict mode ran a study atune cannot run")
    return "Optuna defaults, Optuna pruning order, batch ask, strict mode refuses"


# --8<-- [end:differences]


def main() -> None:
    """Print one line per check."""
    print(f"script        {check_script()}")
    print(f"differences   {check_differences()}")


if __name__ == "__main__":
    main()
