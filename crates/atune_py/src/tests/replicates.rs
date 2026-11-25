//! Multi-seed and replicate execution behavior.

use pyo3::prelude::{PyAnyMethods, Python};

use super::support;

/// 12. A study configured with `n_seeds=3` runs and is deterministic across two
///     runs with the same seed.
///
/// `optimize` delegates to core, so the multi-seed *tune* fan **is** materialized
/// (each trial evaluates its `k` replicates); this asserts the per-trial
/// reproducibility of that fanned run. `n` is still the trial count (a fanned
/// trial is one trial), not the fan width — the dedicated fan-width test below
/// asserts the fan is real.
#[test]
fn n_seeds_study_is_deterministic() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"multiseed_det",
            cr#"
import atune
def run_once():
    study = atune.create_study(direction="minimize", n_seeds=3,
                               aggregate="iqm", seed=9)
    def objective(trial):
        x = trial.suggest_float("x", -2.0, 2.0)
        return x * x
    study.optimize(objective, n_trials=8)
    return [(t.number, t.value) for t in study.trials]
first = run_once()
second = run_once()
identical = (first == second)
n = len(first)
"#,
        );
        let identical: bool = module.getattr("identical").unwrap().extract().unwrap();
        let n: usize = module.getattr("n").unwrap().extract().unwrap();
        assert_eq!(n, 8);
        assert!(
            identical,
            "a multi-seed study must reproduce the same trials"
        );
    });
}

/// 18. The multi-seed tune fan is REALLY materialized through `optimize`: a
///     study with `n_seeds=3` runs the objective `n_trials * 3` times, while
///     recording exactly `n_trials` trials (a fanned trial is one trial, its `k`
///     replicates are sub-results).
///
/// This could not pass before the delegation: the hand-rolled ask/tell loop
/// bypassed core's `run_fan`, so each trial was a single evaluation and the
/// objective ran only `n_trials` times (the fan collapsed).
#[test]
fn multi_seed_fan_runs_the_objective_k_times_per_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"fan_materializes",
            cr#"
import atune
study = atune.create_study(direction="minimize", n_seeds=3, seed=0)
calls = {"n": 0}
def objective(trial):
    x = trial.suggest_float("x", -2.0, 2.0)
    # Every replicate is one objective call; the CRN seed is per-replicate.
    calls["n"] += 1
    seed = trial.replicate_seed  # usable — the RL differentiator's payload
    return (x - 0.3) ** 2
study.optimize(objective, n_trials=5)
n_calls = calls["n"]
n_trials = len(study.trials)
"#,
        );
        let n_calls: usize = module.getattr("n_calls").unwrap().extract().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_trials, 5, "a fanned trial is still one trial");
        assert_eq!(
            n_calls, 15,
            "the objective must run n_trials*n_seeds = 5*3 = 15 times (the fan is real)"
        );
        assert!(
            n_calls > n_trials,
            "the fan must not collapse to one evaluation per trial"
        );
    });
}

/// Even a single-seed study validates protocol names instead of silently
/// treating an unknown aggregate or pairing as the default.
#[test]
fn single_seed_study_rejects_unknown_protocol_settings() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"single_seed_protocol_validation",
            cr#"
import atune

def outcome(**settings):
    try:
        atune.create_study(**settings)
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

bad_aggregate = outcome(aggregate="average")
bad_pairing = outcome(pairing="unpaired")
"#,
        );
        let bad_aggregate: String = module.getattr("bad_aggregate").unwrap().extract().unwrap();
        let bad_pairing: String = module.getattr("bad_pairing").unwrap().extract().unwrap();
        assert!(
            bad_aggregate.starts_with("atune-error:")
                && bad_aggregate.contains("unknown aggregate \"average\""),
            "an unknown aggregate is refused even with default n_seeds: {bad_aggregate:?}"
        );
        assert!(
            bad_pairing.starts_with("atune-error:")
                && bad_pairing.contains("unknown pairing \"unpaired\""),
            "an unknown pairing is refused even with default n_seeds: {bad_pairing:?}"
        );
    });
}

/// A zero tune-seed width remains in the persisted protocol even though it
/// executes as one seed. This keeps the caller's configuration on disk.
#[test]
fn zero_tune_seed_width_is_preserved_in_the_journal() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"zero_tune_seed_width",
            cr#"
import os
import tempfile
from pathlib import Path
import atune

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "zero.atj")
atune.create_study(storage=path, n_seeds=0)
contents = "".join(
    file.read_bytes().decode("utf-8", errors="replace")
    for file in Path(path + ".d").rglob("*")
    if file.is_file()
)
"#,
        );
        let contents: String = module.getattr("contents").unwrap().extract().unwrap();
        assert!(
            contents.contains(r#""tune_seeds":0"#),
            "n_seeds=0 must remain represented in the persisted protocol: {contents:?}"
        );
    });
}

/// 18b. The callback scheduler remains transparent for fan capability and
/// aligned reports: callbacks still run once per logical (not replicate)
/// terminal trial.
#[test]
fn callbacks_preserve_multi_seed_fan_behavior() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"fan_callbacks",
            cr#"
import atune
study = atune.create_study(direction="minimize", n_seeds=2, seed=0)
objective_calls = {"n": 0}
callback_trials = []
def objective(trial):
    objective_calls["n"] += 1
    trial.report(1.0, 1)
    trial.report(0.5, 2)
    return 0.5
def callback(study_arg, trial):
    assert study_arg is study
    callback_trials.append(trial.number)
study.optimize(objective, n_trials=3, callbacks=[callback])
n_objective_calls = objective_calls["n"]
n_callback_calls = len(callback_trials)
n_trials = len(study.trials)
"#,
        );
        let n_objective_calls: usize = module
            .getattr("n_objective_calls")
            .unwrap()
            .extract()
            .unwrap();
        let n_callback_calls: usize = module
            .getattr("n_callback_calls")
            .unwrap()
            .extract()
            .unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_objective_calls, 6, "three two-seed fans must all run");
        assert_eq!(n_callback_calls, 3, "callback runs once per logical trial");
        assert_eq!(n_trials, 3);
    });
}

/// 20. Common-random-numbers reproducibility: with `n_seeds=2, pairing="paired"`
///     the per-replicate seeds an objective reads are stable across two runs of
///     the same study seed, and replicate *j*'s seed is common across trials (the
///     CRN property the multi-seed protocol exists for).
#[test]
fn paired_replicate_seeds_are_stable_and_common() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"crn_seeds",
            cr#"
import atune
def run_once():
    study = atune.create_study(direction="minimize", n_seeds=2,
                               pairing="paired", seed=123)
    seen = []
    def objective(trial):
        x = trial.suggest_float("x", 0.0, 1.0)
        seen.append((trial.replicate_index, trial.replicate_seed))
        return x
    study.optimize(objective, n_trials=4)
    return seen
first = run_once()
second = run_once()
identical = (first == second)
n = len(first)
# Under paired CRN, replicate 0 shares one seed across all trials.
replicate0_seeds = set(seed for (idx, seed) in first if idx == 0)
paired_stable = (len(replicate0_seeds) == 1)
# The two replicates of a trial use *different* seeds.
replicate1_seeds = set(seed for (idx, seed) in first if idx == 1)
distinct_replicates = replicate0_seeds.isdisjoint(replicate1_seeds)
"#,
        );
        let identical: bool = module.getattr("identical").unwrap().extract().unwrap();
        let n: usize = module.getattr("n").unwrap().extract().unwrap();
        let paired_stable: bool = module.getattr("paired_stable").unwrap().extract().unwrap();
        let distinct_replicates: bool = module
            .getattr("distinct_replicates")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(n, 8, "4 trials * 2 replicates = 8 objective calls");
        assert!(
            identical,
            "paired replicate seeds must reproduce across two runs of the same study seed"
        );
        assert!(
            paired_stable,
            "under paired CRN, replicate 0's seed is common across trials"
        );
        assert!(
            distinct_replicates,
            "the two replicates of a trial must draw different seeds"
        );
    });
}

/// `fan_sync_steps` runs a Python fan in segments: each replicate resumes from
/// its own checkpoint after every sync step, and the study reaches the same
/// values as an unsynced one. `load_study` accepts the setting too, and a
/// single-seed study refuses it.
#[test]
fn fan_sync_steps_resume_each_python_replicate_from_its_checkpoint() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"fan_sync",
            cr#"
import os, tempfile
import atune

def make_objective(starts):
    def objective(trial):
        x = trial.suggest_float("x", 0.0, 1.0)
        step = trial.parent_step or 0
        starts.append((trial.number, trial.replicate_index, trial.parent_step,
                       trial.parent_checkpoint))
        while step < 30:
            step += 5
            trial.record_checkpoint(step, f"t{trial.number}/r{trial.replicate_index}/s{step}")
            trial.report(x + step, step)
        return x
    return objective

plain_starts, synced_starts = [], []
plain = atune.create_study(n_seeds=3, seed=7)
plain.optimize(make_objective(plain_starts), n_trials=2)
synced = atune.create_study(n_seeds=3, seed=7, fan_sync_steps=[20, 10])
synced.optimize(make_objective(synced_starts), n_trials=2)
same_values = [t.values for t in plain.trials] == [t.values for t in synced.trials]
plain_segments = len(plain_starts)
synced_segments = len(synced_starts)
trial_zero = [s for s in synced_starts if s[0] == 0]

path = os.path.join(tempfile.mkdtemp(), "sync.atj")
atune.create_study(storage=path, n_seeds=2, seed=1)
reopened = atune.load_study(path, fan_sync_steps=[10])
reopened_starts = []
reopened.optimize(make_objective(reopened_starts), n_trials=1)
reopened_segments = len(reopened_starts)

try:
    atune.create_study(fan_sync_steps=[10])
    single_seed = "accepted"
except atune.AtuneError as error:
    single_seed = str(error)

# A refused setting persists no study, so the file stays usable.
refused = os.path.join(tempfile.mkdtemp(), "refused.atj")
try:
    atune.create_study(storage=refused, fan_sync_steps=[10])
except atune.AtuneError:
    pass
atune.create_study(storage=refused, n_seeds=2, fan_sync_steps=[10])
"#,
        );
        let get = |name: &str| module.getattr(name).unwrap();
        assert!(get("same_values").extract::<bool>().unwrap());
        assert_eq!(get("plain_segments").extract::<usize>().unwrap(), 6);
        assert_eq!(get("synced_segments").extract::<usize>().unwrap(), 18);
        let trial_zero: Vec<SegmentStart> = get("trial_zero").extract().unwrap();
        let expected: Vec<_> = [None, Some(10_u64), Some(20)]
            .into_iter()
            .flat_map(|step| {
                (0..3_u32).map(move |replicate| {
                    (
                        0,
                        Some(replicate),
                        step,
                        step.map(|step| format!("t0/r{replicate}/s{step}")),
                    )
                })
            })
            .collect();
        assert_eq!(trial_zero, expected);
        assert_eq!(get("reopened_segments").extract::<usize>().unwrap(), 4);
        let single_seed: String = get("single_seed").extract().unwrap();
        assert!(single_seed.contains("fan"), "{single_seed}");
    });
}
type SegmentStart = (u64, Option<u32>, Option<u64>, Option<String>);
