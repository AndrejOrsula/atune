//! Embedded-Python tests — the crate's normal-gate coverage of the FFI.
//!
//! Each test initializes the interpreter with [`crate::init_python`] (which
//! registers `atune` via `append_to_inittab!`, so `import atune` exercises the
//! real module) and runs a Python objective as a code string, the way a user
//! would. Extension-module is off in this build, so libpython is linked and the
//! interpreter runs in-process.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "tests may panic and assert exact values"
)]

use pyo3::prelude::*;
use pyo3::types::PyModule;

/// Runs `code` as a fresh module named `name` and returns it for attribute
/// reads. Panics (failing the test) if the code raises.
fn run<'py>(py: Python<'py>, name: &std::ffi::CStr, code: &std::ffi::CStr) -> Bound<'py, PyModule> {
    PyModule::from_code(py, code, c"test.py", name)
        .unwrap_or_else(|error| panic!("python raised:\n{error}"))
}

/// 1. `optimize` reaches the optimum of a 1-D bowl with TPE.
#[test]
fn optimize_reaches_the_optimum() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"reach_optimum",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           sampler=atune.samplers.Tpe(), seed=0)
def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    return (x - 0.3) ** 2
study.optimize(objective, n_trials=40)
best = study.best_trial
best_value = best.value
best_x = best.params["x"]
"#,
        );
        let best_value: f64 = module.getattr("best_value").unwrap().extract().unwrap();
        let best_x: f64 = module.getattr("best_x").unwrap().extract().unwrap();
        assert!(best_value < 0.1, "best value {best_value} is not small");
        assert!(
            (best_x - 0.3).abs() < 0.5,
            "best x {best_x} is not near 0.3"
        );
    });
}

/// 2. Raising `atune.Pruned` records the trial `pruned` and `optimize`
///    continues over the remaining trials.
#[test]
fn prune_records_pruned_and_optimize_continues() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"prune_records",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
count = {"n": 0}
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    count["n"] += 1
    if count["n"] % 3 == 0:
        raise atune.Pruned()
    return x
study.optimize(objective, n_trials=9)
states = [t.state for t in study.trials()]
n_total = len(states)
n_pruned = sum(1 for s in states if s == "pruned")
n_complete = sum(1 for s in states if s == "complete")
"#,
        );
        let n_total: usize = module.getattr("n_total").unwrap().extract().unwrap();
        let n_pruned: usize = module.getattr("n_pruned").unwrap().extract().unwrap();
        let n_complete: usize = module.getattr("n_complete").unwrap().extract().unwrap();
        assert_eq!(n_total, 9, "every trial should be recorded");
        assert_eq!(n_pruned, 3, "every third trial is pruned");
        assert_eq!(n_complete, 6, "the rest complete — the loop continued");
    });
}

/// 3. The same seed yields the same best trial number and params.
#[test]
fn same_seed_is_deterministic() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"determinism",
            cr#"
import atune
def run_once():
    study = atune.create_study(direction="minimize",
                               sampler=atune.samplers.Tpe(), seed=7)
    def objective(trial):
        x = trial.suggest_float("x", -5.0, 5.0)
        y = trial.suggest_float("y", -5.0, 5.0)
        return x * x + y * y
    study.optimize(objective, n_trials=25)
    best = study.best_trial
    return (best.number, best.params["x"], best.params["y"])
first = run_once()
second = run_once()
identical = (first == second)
"#,
        );
        let identical: bool = module.getattr("identical").unwrap().extract().unwrap();
        assert!(identical, "same seed must reproduce the same best trial");
    });
}

/// 4. An objective that raises a foreign exception makes `optimize` raise and
///    records the trial `failed`.
#[test]
fn exception_propagates_and_records_failed() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"exception_prop",
            cr#"
import atune
study = atune.create_study(seed=0)
def objective(trial):
    trial.suggest_float("x", 0.0, 1.0)
    raise ValueError("boom")
raised = ""
try:
    study.optimize(objective, n_trials=5)
except Exception as error:
    raised = str(error)
states = [t.state for t in study.trials()]
n_failed = sum(1 for s in states if s == "failed")
"#,
        );
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        let n_failed: usize = module.getattr("n_failed").unwrap().extract().unwrap();
        assert!(raised.contains("boom"), "propagated message was {raised:?}");
        assert!(n_failed >= 1, "the failing trial must be recorded failed");
    });
}

/// 5. The manual `ask`/`tell` round-trip drives the study and updates
///    `best_trial`.
#[test]
fn ask_tell_round_trip() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"ask_tell",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           sampler=atune.samplers.Tpe(), seed=1)
for _ in range(15):
    trial = study.ask()
    x = trial.suggest_float("x", 0.0, 1.0)
    study.tell(trial, (x - 0.3) ** 2)
best = study.best_trial
best_value = best.value
best_x = best.params["x"]
n_trials = len(study.trials())
"#,
        );
        let best_value: f64 = module.getattr("best_value").unwrap().extract().unwrap();
        let best_x: f64 = module.getattr("best_x").unwrap().extract().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_trials, 15);
        assert!(
            best_value < 0.2,
            "ask/tell best value {best_value} not small"
        );
        assert!(
            (best_x - 0.3).abs() < 0.6,
            "ask/tell best x {best_x} not near 0.3"
        );
    });
}

/// 6. `optimize(..., n_jobs=4)` completes and records exactly `n_trials`.
#[test]
fn n_jobs_completes_all_trials() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"n_jobs",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    return x * x
study.optimize(objective, n_trials=20, n_jobs=4)
n_trials = len(study.trials())
has_best = study.best_trial is not None
"#,
        );
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        let has_best: bool = module.getattr("has_best").unwrap().extract().unwrap();
        assert_eq!(n_trials, 20, "four workers must run exactly 20 trials");
        assert!(has_best, "a best trial must exist");
    });
}

/// 8. The interaction bug (the must-fix: a study with a real pruning
///    scheduler whose objective CATCHES `atune.Pruned` and returns a normal
///    float is still recorded `pruned`, not `complete` — the loop consults the
///    context, mirroring core's `run_trial` (`TrialCtx::is_pruned`).
///
/// This BITES: with the consult reverted, every caught-and-returned trial is
/// recorded `complete` and `n_pruned` is `0` (verified by hand — see the report).
#[test]
fn catching_pruned_and_returning_still_records_pruned() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"catch_pruned",
            cr#"
import atune
sched = atune.schedulers.Median(n_startup_trials=1, min_trials=1)
study = atune.create_study(direction="minimize", scheduler=sched, seed=0)
count = {"n": 0}
def objective(trial):
    trial.suggest_float("x", 0.0, 1.0)
    n = count["n"]
    count["n"] += 1
    # The first three trials report a good (low) curve and complete, forming the
    # baseline; every later trial reports a much worse curve and is pruned.
    base = 0.0 if n < 3 else 100.0
    for step in range(1, 6):
        try:
            trial.report(step, base + float(step))
        except atune.Pruned:
            break  # caught: the objective still returns a normal value below
    return 0.0
study.optimize(objective, n_trials=8)
states = [t.state for t in study.trials()]
n_pruned = sum(1 for s in states if s == "pruned")
n_complete = sum(1 for s in states if s == "complete")
"#,
        );
        let n_pruned: usize = module.getattr("n_pruned").unwrap().extract().unwrap();
        let n_complete: usize = module.getattr("n_complete").unwrap().extract().unwrap();
        assert!(
            n_pruned >= 1,
            "a trial the scheduler pruned must be recorded pruned even though the objective \
             caught atune.Pruned and returned a value (got {n_pruned} pruned)"
        );
        assert_eq!(n_complete, 3, "only the baseline trials complete");
    });
}

/// 9. A pruning scheduler that the objective lets propagate prunes at least one
///    trial over N (Asha, `atune.Pruned` propagates naturally).
#[test]
fn asha_prunes_at_least_one_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"asha_prune",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           scheduler=atune.schedulers.Asha(1, 27), seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 10.0)
    value = x
    for step in range(1, 28):
        trial.report(step, x * float(step))  # bad x -> high, pruned at a rung
        value = x * float(step)
    return value
study.optimize(objective, n_trials=30)
states = [t.state for t in study.trials()]
n_pruned = sum(1 for s in states if s == "pruned")
n_total = len(states)
"#,
        );
        let n_pruned: usize = module.getattr("n_pruned").unwrap().extract().unwrap();
        let n_total: usize = module.getattr("n_total").unwrap().extract().unwrap();
        assert_eq!(n_total, 30);
        assert!(n_pruned >= 1, "ASHA must prune at least one weak trial");
    });
}

/// 10. Each of `Qmc`/`Dehb`/`CmaEs` drives a small single-objective study, and
///     `Nsga2` a two-objective one, without error.
#[test]
fn new_samplers_each_drive_a_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"new_samplers",
            cr#"
import atune

def run_single(sampler):
    study = atune.create_study(direction="minimize", sampler=sampler, seed=1)
    def objective(trial):
        x = trial.suggest_float("x", -5.0, 5.0)
        y = trial.suggest_float("y", -5.0, 5.0)
        return x * x + y * y
    study.optimize(objective, n_trials=12)
    return len(study.trials())

n_qmc = run_single(atune.samplers.Qmc())
n_dehb = run_single(atune.samplers.Dehb(1, 27))
n_cmaes = run_single(atune.samplers.CmaEs(initial_sigma=0.3))

study = atune.create_study(direction=["minimize", "minimize"],
                           sampler=atune.samplers.Nsga2(population_size=8), seed=2)
def multi(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    return [x, 1.0 - x]
study.optimize(multi, n_trials=16)
n_nsga = len(study.trials())
n_front = len(study.best_trials)
"#,
        );
        for name in ["n_qmc", "n_dehb", "n_cmaes"] {
            let n: usize = module.getattr(name).unwrap().extract().unwrap();
            assert_eq!(n, 12, "{name} should run 12 trials");
        }
        let n_nsga: usize = module.getattr("n_nsga").unwrap().extract().unwrap();
        let n_front: usize = module.getattr("n_front").unwrap().extract().unwrap();
        assert_eq!(n_nsga, 16);
        assert!(n_front >= 1, "NSGA-II should populate a Pareto front");
    });
}

/// 11. A multi-objective study exposes a non-empty `best_trials`/`pareto_front`
///     and `best_trial is None`.
#[test]
fn multi_objective_reports_a_front() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"multi_front",
            cr#"
import atune
study = atune.create_study(direction=["minimize", "maximize"], seed=0,
                           metric_names=["loss", "reward"])
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    return [x * x, x]
study.optimize(objective, n_trials=20)
n_best = len(study.best_trials)
n_pareto = len(study.pareto_front())
best_is_none = study.best_trial is None
"#,
        );
        let n_best: usize = module.getattr("n_best").unwrap().extract().unwrap();
        let n_pareto: usize = module.getattr("n_pareto").unwrap().extract().unwrap();
        let best_is_none: bool = module.getattr("best_is_none").unwrap().extract().unwrap();
        assert!(n_best >= 1, "a multi-objective study has a non-empty front");
        assert_eq!(n_best, n_pareto, "best_trials and pareto_front agree");
        assert!(
            best_is_none,
            "best_trial is None for a multi-objective study"
        );
    });
}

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
        let module = run(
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
    return [(t.number, t.value) for t in study.trials()]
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

/// 13. `trials_dataframe()` has the right columns, equal lengths, correct
///     categorical labels, and NaN for a param a trial did not suggest.
#[test]
fn trials_dataframe_has_columns_and_labels() {
    crate::init_python();
    Python::attach(|py| {
        // Probe for numpy at runtime; the dataframe export needs it.
        if py.import("numpy").is_err() {
            eprintln!("skipping trials_dataframe test: numpy is not importable");
            return;
        }
        let module = run(
            py,
            c"dataframe",
            cr#"
import math
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    opt = trial.suggest_categorical("opt", ["adam", "sgd"])
    if x < 0.5:
        trial.suggest_float("y", 0.0, 1.0)  # only some trials record y
    return x
study.optimize(objective, n_trials=12)
df = study.trials_dataframe()
cols = set(df.keys())
lengths = {len(df[c]) for c in df}
n = len(df["number"])
number_dtype = str(df["number"].dtype)
value_has_no_nan = not any(math.isnan(v) for v in df["value"])
opt_labels = set(str(v) for v in df["param_opt"])
opt_ok = opt_labels.issubset({"adam", "sgd"})
y_has_nan = any(v is not None and math.isnan(v) for v in df["param_y"])
"#,
        );
        let cols: std::collections::HashSet<String> =
            module.getattr("cols").unwrap().extract().unwrap();
        for expected in [
            "number",
            "state",
            "value",
            "param_x",
            "param_opt",
            "param_y",
        ] {
            assert!(cols.contains(expected), "missing column {expected}");
        }
        let lengths: std::collections::HashSet<usize> =
            module.getattr("lengths").unwrap().extract().unwrap();
        assert_eq!(
            lengths,
            [12].into_iter().collect(),
            "all columns equal length 12"
        );
        let n: usize = module.getattr("n").unwrap().extract().unwrap();
        assert_eq!(n, 12);
        let number_dtype: String = module.getattr("number_dtype").unwrap().extract().unwrap();
        assert_eq!(number_dtype, "int64");
        let value_has_no_nan: bool = module
            .getattr("value_has_no_nan")
            .unwrap()
            .extract()
            .unwrap();
        let opt_ok: bool = module.getattr("opt_ok").unwrap().extract().unwrap();
        let y_has_nan: bool = module.getattr("y_has_nan").unwrap().extract().unwrap();
        assert!(value_has_no_nan, "every completed trial has a value");
        assert!(opt_ok, "categorical column carries choice-set labels");
        assert!(y_has_nan, "a trial missing param y has NaN in its column");
    });
}

/// 14. `lineage()` returns one node per trial, with correct numbers and roots.
///
/// A PBT study is used; `optimize` now delegates to core, so fork children are
/// materialized (asserted by the dedicated fork test below). This test asserts
/// only the structural invariants — one node per trial, in trial-number order —
/// which hold whether or not any fork fired; the observed fork count is reported.
#[test]
fn lineage_reports_one_node_per_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"lineage",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           scheduler=atune.schedulers.Pbt(1), seed=2024)
count = {"n": 0}
def objective(trial):
    trial.suggest_float("lr", 1e-3, 1.0)
    trial.record_checkpoint(1, "ckpt")
    n = count["n"]
    count["n"] += 1
    trial.report(1, float(n))  # later trials are the worst of the field
    return float(n)
study.optimize(objective, n_trials=9)
nodes = study.lineage()
n_nodes = len(nodes)
n_trials = len(study.trials())
numbers = [node.number for node in nodes]
n_forks = sum(1 for node in nodes if node.is_fork)
"#,
        );
        let n_nodes: usize = module.getattr("n_nodes").unwrap().extract().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        let numbers: Vec<u64> = module.getattr("numbers").unwrap().extract().unwrap();
        let n_forks: usize = module.getattr("n_forks").unwrap().extract().unwrap();
        assert_eq!(n_nodes, n_trials, "one lineage node per trial");
        assert_eq!(
            numbers,
            (0..n_trials as u64).collect::<Vec<_>>(),
            "nodes are in trial-number order"
        );
        // Reported, not asserted: the binding does not materialize PBT forks.
        eprintln!("lineage_reports_one_node_per_trial: observed {n_forks} fork node(s)");
    });
}

/// 15. `reevaluate` re-ranks the top trials on a held-out tune/test split.
///
/// The objective returns `x` during tuning (small `x` wins) and `1 - x` during
/// re-evaluation (large `x` wins), so the test-ranked best is a *different*
/// configuration than the tune-ranked best — the overfitting signal — and the
/// test fan runs `top_k * n_test_seeds` times.
#[test]
fn reevaluate_reranks_on_a_tune_test_split() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"reevaluate",
            cr#"
import atune
phase = {"reeval": False}
calls = {"test": 0}
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    if phase["reeval"]:
        calls["test"] += 1
        return 1.0 - x  # test prefers large x
    return x            # tune prefers small x
study = atune.create_study(direction="minimize", n_test_seeds=2, seed=0)
study.optimize(objective, n_trials=10)
phase["reeval"] = True
report = study.reevaluate(objective, top_k=5)
direction = report.direction
n_entries = len(report.entries)
tune_best_number = report.entries[0].number
best = report.best
reranked = (best is not None and best != tune_best_number)
n_test_calls = calls["test"]
# every entry carries the four fields
gap0 = report.entries[0].overfit_gap
tune0 = report.entries[0].tune_value
test0 = report.entries[0].test_value
"#,
        );
        let direction: String = module.getattr("direction").unwrap().extract().unwrap();
        let n_entries: usize = module.getattr("n_entries").unwrap().extract().unwrap();
        let reranked: bool = module.getattr("reranked").unwrap().extract().unwrap();
        let n_test_calls: usize = module.getattr("n_test_calls").unwrap().extract().unwrap();
        assert_eq!(direction, "minimize");
        assert_eq!(n_entries, 5, "top_k entries");
        assert_eq!(n_test_calls, 10, "top_k * n_test_seeds objective calls");
        assert!(
            reranked,
            "held-out test seeds must re-rank a different best than the tune aggregate"
        );
    });
}

/// 16. Manual `tell` records terminal states: `state=\"pruned\"` and
///     `state=\"failed\"`.
#[test]
fn manual_tell_records_terminal_states() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"manual_tell",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
# complete
t = study.ask(); t.suggest_float("x", 0.0, 1.0); study.tell(t, 0.5)
# pruned
t = study.ask(); t.suggest_float("x", 0.0, 1.0); study.tell(t, state="pruned")
# failed, with a message
t = study.ask(); t.suggest_float("x", 0.0, 1.0); study.tell(t, "boom", state="failed")
states = sorted(s.state for s in study.trials())
errors = [s.error for s in study.trials() if s.state == "failed"]
"#,
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        assert_eq!(states, ["complete", "failed", "pruned"]);
        assert_eq!(errors, [Some("boom".to_owned())]);
    });
}

/// 17. `FrozenTrial.intermediates` returns the `(step, value)` reports.
#[test]
fn intermediates_are_exposed() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"intermediates",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    for step in range(1, 4):
        trial.report(step, x + float(step))
    return x
study.optimize(objective, n_trials=1)
trial = study.trials()[0]
inter = trial.intermediates
steps = [step for (step, value) in inter]
"#,
        );
        let steps: Vec<u64> = module.getattr("steps").unwrap().extract().unwrap();
        assert_eq!(steps, [1, 2, 3], "every reported step is exposed");
    });
}

/// 21. `param_importance()` ranks a dominating parameter first and (normalized)
///  its values sum to one — the PED-ANOVA binding.
///
/// The objective is `x*x + 0.001*y*y`, so `x`'s contribution dwarfs `y`'s; the
/// returned dict is insertion-ordered most-important-first (Optuna-shaped), so
/// its first key must be `x`.
#[test]
fn param_importance_ranks_the_dominant_parameter_first() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"param_importance",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    y = trial.suggest_float("y", -5.0, 5.0)
    return x * x + 0.001 * y * y   # x dominates
study.optimize(objective, n_trials=64)
imp = study.param_importance()
keys = list(imp.keys())
top = keys[0]
n = len(imp)
total = sum(imp.values())
x_gt_y = imp["x"] > imp["y"]
# raw values are un-normalized and need not sum to one
raw = study.param_importance(normalize=False)
raw_top = list(raw.keys())[0]
"#,
        );
        let top: String = module.getattr("top").unwrap().extract().unwrap();
        let n: usize = module.getattr("n").unwrap().extract().unwrap();
        let total: f64 = module.getattr("total").unwrap().extract().unwrap();
        let x_gt_y: bool = module.getattr("x_gt_y").unwrap().extract().unwrap();
        let raw_top: String = module.getattr("raw_top").unwrap().extract().unwrap();
        assert_eq!(n, 2, "both tuned parameters are assessed");
        assert_eq!(top, "x", "the dominating parameter ranks first");
        assert!(x_gt_y, "x must score above y");
        assert!(
            (total - 1.0).abs() < 1e-9,
            "normalized importances sum to one, got {total}"
        );
        assert_eq!(raw_top, "x", "the raw ranking agrees on the top parameter");
    });
}

/// 7. A `Trial` stashed by the objective and touched after `optimize` returns
///    raises `AtuneError` (the liveness guard), rather than crashing.
#[test]
fn expired_trial_raises_atune_error() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"expired_trial",
            cr#"
import atune
study = atune.create_study(seed=0)
stash = {}
def objective(trial):
    stash["trial"] = trial
    return trial.suggest_float("x", 0.0, 1.0)
study.optimize(objective, n_trials=3)
outcome = ""
try:
    stash["trial"].suggest_float("y", 0.0, 1.0)
except atune.AtuneError:
    outcome = "atune-error"
except BaseException as error:
    outcome = "other:" + type(error).__name__
"#,
        );
        let outcome: String = module.getattr("outcome").unwrap().extract().unwrap();
        assert_eq!(
            outcome, "atune-error",
            "an expired trial must raise AtuneError, got {outcome:?}"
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
        let module = run(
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
n_trials = len(study.trials())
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

/// 19. A PBT study materializes fork children and `lineage()` shows them: at
///     least one node reports `is_fork == True` with a parent.
///
/// This could not pass before the delegation: the hand-rolled loop dropped the
/// scheduler's `Decision::Fork` requests entirely, so `lineage()` never showed a
/// fork node.
#[test]
fn pbt_forks_appear_in_lineage() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"pbt_forks",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           scheduler=atune.schedulers.Pbt(1), seed=7)
count = {"n": 0}
def objective(trial):
    trial.suggest_float("lr", 1e-3, 1.0, log=True)
    trial.record_checkpoint(1, "ckpt")  # a fork child resumes from this
    n = count["n"]
    count["n"] += 1
    # A spread of values each interval gives PBT clear top and bottom performers.
    value = float(n % 5)
    trial.report(1, value)
    return value
study.optimize(objective, n_trials=20)
nodes = study.lineage()
n_forks = sum(1 for node in nodes if node.is_fork)
n_with_parent = sum(1 for node in nodes if node.parent is not None)
n_trials = len(study.trials())
"#,
        );
        let n_forks: usize = module.getattr("n_forks").unwrap().extract().unwrap();
        let n_with_parent: usize = module.getattr("n_with_parent").unwrap().extract().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(
            n_trials, 20,
            "the budget bounds total trials (roots + forks)"
        );
        assert!(
            n_forks >= 1,
            "a PBT study must materialize at least one fork child (got {n_forks})"
        );
        assert!(
            n_with_parent >= 1,
            "a fork node must record its parent (got {n_with_parent})"
        );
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
        let module = run(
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

/// The load-per-`optimize` resume path accumulates trials and is deterministic
/// with a *stateful* sampler (CMA-ES). Two `optimize` calls on one study must
/// **continue** the evolution (16 trials total, not a restart), and two
/// identical split schedules under the same seed must reproduce bit-for-bit —
/// which holds only if `load` restores the persisted sampler state exactly
/// (the contract the delegated `optimize` rests on).
#[test]
fn split_optimize_accumulates_and_is_deterministic() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"split_optimize",
            cr#"
import atune

def bowl(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    y = trial.suggest_float("y", -5.0, 5.0)
    return (x - 0.3) ** 2 + (y + 1.0) ** 2

def split_run():
    s = atune.create_study(direction="minimize",
                           sampler=atune.samplers.CmaEs(), seed=7)
    s.optimize(bowl, n_trials=8)   # first half
    s.optimize(bowl, n_trials=8)   # resumes: continues the CMA-ES evolution
    return s

b = split_run()
c = split_run()
count = len(b.trials())
best_b = (b.best_trial.params["x"], b.best_trial.params["y"], b.best_trial.value)
best_c = (c.best_trial.params["x"], c.best_trial.params["y"], c.best_trial.value)
identical = best_b == best_c
"#,
        );
        let count: usize = module.getattr("count").unwrap().extract().unwrap();
        let identical: bool = module.getattr("identical").unwrap().extract().unwrap();
        assert_eq!(
            count, 16,
            "two optimize(8) calls must accumulate to 16 trials, not restart"
        );
        assert!(
            identical,
            "the split/resume path must be deterministic (load restores CMA-ES state exactly)"
        );
    });
}

/// 23. The submodules are **importable**, not merely reachable as attributes.
///
/// `PyModule::new` + `add_submodule` sets an attribute on the parent and
/// nothing else, so `atune.samplers.Tpe` worked while `import atune.samplers`
/// raised `ModuleNotFoundError` — Python's import machinery reads
/// `sys.modules`, which nothing wrote to
/// This test is the
/// exact pair of statements that used to fail, plus the two invariants the fix
/// has to keep true: the dotted `__name__`, and `sys.modules` holding the very
/// same object the parent attribute holds (two distinct submodule objects would
/// give `import atune.samplers` and `atune.samplers` different `Tpe`s).
#[test]
fn submodules_are_importable() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"submodule_imports",
            cr#"
# The parent is imported first, deliberately, and this ordering is load-bearing
# *in this build only*. A module registered through `append_to_inittab!` is a
# built-in, and a built-in is not a package: it has no `__path__`. So
# `import atune.samplers` succeeds here only because module init inserts
# `sys.modules["atune.samplers"]`, and a test thread that runs it while another
# thread is still inside `PyInit_atune` sees `'atune' is not a package`
# (measured: 3 failures in 12 runs of the whole test binary on 32 cores).
# Importing the parent first makes that window unreachable.
#
# The shipped wheel does not have this asymmetry — maturin generates a real
# `atune/__init__.py`, so `atune` is a genuine package there and the import
# machinery resolves the submodule normally. That is why the fix belongs in the
# test rather than in the registration.
import atune
import atune.samplers
from atune.schedulers import Asha

import sys
sampler_names = sys.modules["atune.samplers"].__name__
scheduler_names = sys.modules["atune.schedulers"].__name__
same_object = sys.modules["atune.samplers"] is atune.samplers
asha_is_factory = Asha is atune.schedulers.Asha

# The handles the factories produce still drive a study.
study = atune.create_study(direction="minimize",
                           sampler=atune.samplers.Tpe(),
                           scheduler=Asha(1, 8),
                           seed=0)
study.optimize(lambda t: (t.suggest_float("x", -1.0, 1.0)) ** 2, n_trials=4)
n_trials = len(study.trials())
"#,
        );
        let sampler_name: String = module.getattr("sampler_names").unwrap().extract().unwrap();
        let scheduler_name: String = module
            .getattr("scheduler_names")
            .unwrap()
            .extract()
            .unwrap();
        let same_object: bool = module.getattr("same_object").unwrap().extract().unwrap();
        let asha_is_factory: bool = module
            .getattr("asha_is_factory")
            .unwrap()
            .extract()
            .unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(sampler_name, "atune.samplers");
        assert_eq!(scheduler_name, "atune.schedulers");
        assert!(
            same_object,
            "sys.modules and the parent attribute must hold the same submodule object"
        );
        assert!(
            asha_is_factory,
            "`from atune.schedulers import Asha` must \
                                  bind the module's own factory"
        );
        assert_eq!(n_trials, 4);
    });
}

/// 24. Every symbol the `pystub` generator walks is reachable from the live
///     module, and the two submodules declare an `__all__`.
///
/// The generator's whole design rests on pyo3 keeping a registry the code
/// already maintains:
/// `__all__` per module, `__text_signature__` per callable, `__doc__` from the
/// `///` comments. If a pyo3 upgrade stopped emitting any of the three, the
/// generator would fail in CI with no explanation of which assumption broke;
/// this test names them.
#[test]
fn the_live_module_carries_the_registries_the_stub_generator_reads() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"stub_registries",
            cr#"
import atune

top = sorted(atune.__all__)
samplers = sorted(atune.samplers.__all__)
schedulers = sorted(atune.schedulers.__all__)
create_study_signature = atune.create_study.__text_signature__
tpe_signature = atune.samplers.Tpe.__text_signature__
optimize_doc_starts = atune.Study.optimize.__doc__.startswith("Optimizes")
"#,
        );
        let top: Vec<String> = module.getattr("top").unwrap().extract().unwrap();
        let samplers: Vec<String> = module.getattr("samplers").unwrap().extract().unwrap();
        let schedulers: Vec<String> = module.getattr("schedulers").unwrap().extract().unwrap();
        let create_study_signature: String = module
            .getattr("create_study_signature")
            .unwrap()
            .extract()
            .unwrap();
        let tpe_signature: String = module.getattr("tpe_signature").unwrap().extract().unwrap();
        let optimize_doc_starts: bool = module
            .getattr("optimize_doc_starts")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(
            top,
            [
                "AtuneError",
                "FrozenTrial",
                "LineageNode",
                "Paused",
                "Pruned",
                "ReevalEntry",
                "ReevalReport",
                "Study",
                "Trial",
                "create_study",
                "samplers",
                "schedulers",
            ]
        );
        assert_eq!(
            samplers,
            ["CmaEs", "Dehb", "Nsga2", "Qmc", "Random", "Sampler", "Tpe"]
        );
        assert_eq!(
            schedulers,
            [
                "Asha",
                "Hyperband",
                "Median",
                "Patient",
                "Pbt",
                "Percentile",
                "Scheduler",
                "Wilcoxon",
            ]
        );
        assert!(
            create_study_signature.starts_with("(direction=None, *, sampler=None"),
            "{create_study_signature}"
        );
        assert_eq!(
            tpe_signature,
            "(*, seed=None, n_startup_trials=10, n_ei_candidates=24, \
                                   gamma=0.25, prior_weight=1.0, constant_liar=True)"
        );
        assert!(
            optimize_doc_starts,
            "pyo3 must keep setting __doc__ from ///"
        );
    });
}
