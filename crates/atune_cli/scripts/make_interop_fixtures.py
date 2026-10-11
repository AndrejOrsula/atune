"""Generate the Optuna 5.0.0 and rustuna 0.1.1 journal fixtures for atune's import tests.

Run with an environment holding optuna==5.0.0 and rustuna==0.1.1 (CPython >= 3.11):
    python crates/atune_cli/scripts/make_interop_fixtures.py OUT_DIR
"""

import os
import sys


def optuna5(path):
    import optuna

    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(path)
    )
    study = optuna.create_study(
        study_name="optuna5-constrained",
        storage=storage,
        directions=["minimize", "maximize"],
        sampler=optuna.samplers.RandomSampler(seed=7),
    )
    study.set_user_attr("origin", "optuna 5.0.0")

    def objective(trial):
        x = trial.suggest_float("x", -2.0, 2.0)
        n = trial.suggest_int("n", 1, 4)
        kind = trial.suggest_categorical("kind", ["a", "b"])
        trial.set_user_attr("note", f"t{trial.number}")
        trial.set_constraint("c0", x - 1.0)
        trial.set_constraint("c1", 0.5 - n)
        return x * x, float(n) + (kind == "b")

    study.optimize(objective, n_trials=4)


def rustuna_journal(path):
    import rustuna

    storage = rustuna.storages.JournalFileStorage(path)
    study = rustuna.create_study(
        study_name="rustuna-constrained",
        storage=storage,
        directions=["minimize", "maximize"],
        sampler=rustuna.samplers.RandomSampler(seed=7),
    )
    study.set_user_attr("origin", "rustuna 0.1.1")

    def objective(trial):
        x = trial.suggest_float("x", -2.0, 2.0)
        n = trial.suggest_int("n", 1, 4)
        trial.set_user_attr("note", f"t{trial.number}")
        trial.set_constraint("c0", x - 1.0)
        trial.set_constraint("c1", 0.5 - n)
        return x * x, float(n)

    study.optimize(objective, n_trials=4)
    # Discard the last trial so the journal carries op 10 (DISCARD_TRIALS).
    last = study.trials[-1]
    storage.discard_trials(
        [storage.get_trial_id_from_study_id_trial_number(last.study_id, last.number)]
    )


def main():
    import optuna

    __import__("rustuna")
    out = sys.argv[1]

    assert optuna.__version__ == "5.0.0", optuna.__version__

    for name, fn in (
        ("optuna5_constrained_v1.journal", optuna5),
        ("rustuna_constrained_v1.journal", rustuna_journal),
    ):
        path = os.path.join(out, name)
        if os.path.exists(path):
            os.remove(path)
        fn(path)
        print(path)


if __name__ == "__main__":
    main()
