//! Python study analysis, objective summaries, and lineage views.

use pyo3::prelude::{Bound, PyAnyMethods, Python};

use super::support;
use crate::test_support::TempDir;
use atune_facade::importance::{self, ParamImportance};
use atune_facade::space::{Assignment, ParamValue, Scale};
use atune_facade::storage::{JournalStorage, Storage};
use atune_facade::trial::TrialTemplate;
use atune_facade::{Budget, Study, StudyConfig};
use std::path::Path;
use std::sync::Arc;

/// `param_importance(conditional=True)` scores a parameter that only one branch
/// suggests, which the default PED-ANOVA leaves out.
#[test]
fn conditional_importance_scores_branch_only_parameters() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"conditional_importance",
            cr#"
import atune

imp = atune.create_study(direction="minimize", seed=5)
def branchy(trial):
    # `x` and `y` each exist on one branch only, so the conditional evaluator
    # has absent trials to score; a fixed space would make both agree.
    kind = trial.suggest_categorical("kind", ["a", "b"])
    if kind == "a":
        return trial.suggest_float("x", 0.0, 1.0)
    return 1.0 + trial.suggest_float("y", 0.0, 1.0)
imp.optimize(branchy, n_trials=30)
plain = imp.param_importance()
cond = imp.param_importance(conditional=True)
scores_branch_only = "y" in cond and "y" not in plain and "x" in cond
"#,
        );
        let ok: bool = module
            .getattr("scores_branch_only")
            .unwrap()
            .extract()
            .unwrap();
        assert!(ok);
    });
}

/// 11. A multi-objective study exposes a non-empty `best_trials`/`pareto_front`
///     and `best_trial is None`.
#[test]
fn multi_objective_reports_a_front() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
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

/// 13. `trials_dataframe()` has the right columns, equal lengths, correct
///     categorical labels, and NaN for a param a trial did not suggest.
#[test]
fn trials_dataframe_has_columns_and_labels() {
    use std::collections::HashSet;

    crate::init_python();
    Python::attach(|py| {
        // The dataframe export needs numpy at runtime.
        if !support::numpy_or_skip(py, "the trials_dataframe test") {
            return;
        }
        let module = support::run(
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
        let cols: HashSet<String> = module.getattr("cols").unwrap().extract().unwrap();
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
        let lengths: HashSet<usize> = module.getattr("lengths").unwrap().extract().unwrap();
        assert_eq!(lengths, HashSet::from([12]), "all columns equal length 12");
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

/// A pruned multi-objective trial whose last report has the wrong width must
/// fail closed in every objective column. It must not expose the one value it
/// happened to report as a partial objective vector.
#[test]
fn trials_dataframe_nan_fills_every_wrong_width_objective() {
    crate::init_python();
    Python::attach(|py| {
        if !support::numpy_or_skip(py, "the trials_dataframe test") {
            return;
        }
        let module = support::run(
            py,
            c"dataframe_wrong_width",
            cr#"
import math
import atune

study = atune.create_study(direction=["minimize", "maximize"], seed=0)
def objective(trial):
    trial.report(0.25, 1)  # one value in a two-objective study
    raise atune.Pruned()

study.optimize(objective, n_trials=1)
df = study.trials_dataframe()
all_nan = math.isnan(df["values_0"][0]) and math.isnan(df["values_1"][0])
"#,
        );
        let all_nan: bool = module.getattr("all_nan").unwrap().extract().unwrap();
        assert!(
            all_nan,
            "a wrong-width objective vector must be NaN in every objective column"
        );
    });
}

/// A full-width multi-objective result maps each direction to its own column.
#[test]
fn study_dataframe_preserves_each_objective_value() {
    crate::init_python();
    Python::attach(|py| {
        if !support::numpy_or_skip(py, "the trials_dataframe test") {
            return;
        }
        let module = support::run(
            py,
            c"dataframe_objective_columns",
            cr#"
import atune

study = atune.create_study(direction=["minimize", "maximize"], seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    return [x, 1.0 - x]

study.optimize(objective, n_trials=3)
df = study.trials_dataframe()
values_0 = df["values_0"].tolist()
values_1 = df["values_1"].tolist()
trial_values = [trial.values for trial in study.trials]
"#,
        );
        let values_0: Vec<f64> = module.getattr("values_0").unwrap().extract().unwrap();
        let values_1: Vec<f64> = module.getattr("values_1").unwrap().extract().unwrap();
        let trial_values: Vec<Vec<f64>> =
            module.getattr("trial_values").unwrap().extract().unwrap();
        assert_eq!(values_0.len(), 3);
        assert_eq!(values_1.len(), 3);
        for (index, values) in trial_values.iter().enumerate() {
            assert_eq!(values.len(), 2, "trial {index} stores both objectives");
            assert_eq!(values_0[index], values[0], "first objective column");
            assert_eq!(values_1[index], values[1], "second objective column");
        }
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
        let module = support::run(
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
    trial.report(float(n), 1)  # later trials are the worst of the field
    return float(n)
study.optimize(objective, n_trials=9)
nodes = study.lineage()
n_nodes = len(nodes)
n_trials = len(study.trials)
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
        let module = support::run(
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
entries = report.entries
entries_type = type(entries).__name__
entry_numbers = [entry.number for entry in entries]
same_entries = entries is report.entries
entries.append("marker")
mutation_visible = report.entries[-1] == "marker"
entries.pop()
assignment_error = None
try:
    report.entries = []
except Exception as error:
    assignment_error = type(error).__name__
"#,
        );
        let direction: String = module.getattr("direction").unwrap().extract().unwrap();
        let n_entries: usize = module.getattr("n_entries").unwrap().extract().unwrap();
        let tune_best_number: u64 = module
            .getattr("tune_best_number")
            .unwrap()
            .extract()
            .unwrap();
        let reranked: bool = module.getattr("reranked").unwrap().extract().unwrap();
        let n_test_calls: usize = module.getattr("n_test_calls").unwrap().extract().unwrap();
        let entries_type: String = module.getattr("entries_type").unwrap().extract().unwrap();
        let entry_numbers: Vec<u64> = module.getattr("entry_numbers").unwrap().extract().unwrap();
        let same_entries: bool = module.getattr("same_entries").unwrap().extract().unwrap();
        let mutation_visible: bool = module
            .getattr("mutation_visible")
            .unwrap()
            .extract()
            .unwrap();
        let assignment_error: String = module
            .getattr("assignment_error")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(direction, "minimize");
        assert_eq!(n_entries, 5, "top_k entries");
        assert_eq!(n_test_calls, 10, "top_k * n_test_seeds objective calls");
        assert_eq!(entries_type, "list");
        assert_eq!(entry_numbers.len(), n_entries);
        assert_eq!(entry_numbers[0], tune_best_number);
        assert!(same_entries, "entries returns the same Python list object");
        assert!(mutation_visible, "entries list mutations remain visible");
        assert_eq!(assignment_error, "AttributeError");
        assert!(
            reranked,
            "held-out test seeds must re-rank a different best than the tune aggregate"
        );
    });
}

/// 17. `FrozenTrial.intermediates` returns the `(step, value)` reports.
#[test]
fn intermediates_are_exposed() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"intermediates",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    for step in range(1, 4):
        trial.report(x + float(step), step)
    return x
study.optimize(objective, n_trials=1)
trial = study.trials[0]
inter = trial.intermediates
steps = [step for (step, value) in inter]
"#,
        );
        let steps: Vec<u64> = module.getattr("steps").unwrap().extract().unwrap();
        assert_eq!(steps, [1, 2, 3], "every reported step is exposed");
    });
}

/// 21. `param_importance()` ranks a dominating parameter first and (normalized)
///     its values sum to one — the PED-ANOVA binding.
///
/// The objective is `x*x + 0.001*y*y`, so `x`'s contribution dwarfs `y`'s; the
/// returned dict is insertion-ordered most-important-first (Optuna-shaped), so
/// its first key must be `x`.
#[test]
fn param_importance_ranks_the_dominant_parameter_first() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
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

#[test]
fn constrained_python_analysis_uses_the_snapshot_population() {
    crate::init_python();
    let dir = TempDir::new("py-constrained");
    let path = dir.join("study.atj");
    let expected = write_constrained_python_analysis_study(&path);

    Python::attach(|py| {
        let loaded = crate::load_study(
            path.to_str().unwrap(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let study = Bound::new(py, loaded).unwrap();
        let best_number: u64 = study
            .getattr("best_trial")
            .unwrap()
            .getattr("number")
            .unwrap()
            .extract()
            .unwrap();
        let front = study.call_method0("pareto_front").unwrap();
        let front_numbers: Vec<u64> = front
            .try_iter()
            .unwrap()
            .map(|trial| trial.unwrap().getattr("number").unwrap().extract().unwrap())
            .collect();
        let importance = study.call_method0("param_importance").unwrap();
        let items = py
            .import("builtins")
            .unwrap()
            .getattr("list")
            .unwrap()
            .call1((importance.call_method0("items").unwrap(),))
            .unwrap();
        let actual: Vec<(String, f64)> = items.extract().unwrap();

        assert_eq!(study.call_method0("get_trials").unwrap().len().unwrap(), 4);
        let constraints: Vec<Option<Vec<f64>>> = study
            .getattr("trials")
            .unwrap()
            .try_iter()
            .unwrap()
            .map(|trial| {
                trial
                    .unwrap()
                    .getattr("constraints")
                    .unwrap()
                    .extract()
                    .unwrap()
            })
            .collect();
        assert_eq!(
            constraints,
            vec![
                Some(vec![1.0]),
                Some(vec![-1.0]),
                Some(vec![-1.0]),
                Some(vec![-1.0])
            ],
            "trial listings expose constraints from the canonical hydrated snapshot"
        );
        assert_eq!(best_number, 1, "the attractive infeasible trial cannot win");
        assert_eq!(
            front_numbers,
            vec![1],
            "the canonical front is feasible first"
        );
        assert_eq!(actual.len(), expected.len());
        for (
            (actual_name, actual_value),
            ParamImportance {
                name: expected_name,
                importance: expected_value,
            },
        ) in actual.iter().zip(expected.iter())
        {
            assert_eq!(
                actual_name, expected_name,
                "importance order follows snapshot"
            );
            assert_eq!(
                actual_value, expected_value,
                "importance uses snapshot view"
            );
        }
    });
}

/// A Python reporting read hydrates the same constraint state as core's
/// canonical snapshot. An infeasible trial with the best objective value must
/// not win `best_trial`, `pareto_front`, or the importance population, while
/// `trials`/`get_trials` retain listing semantics while exposing the hydrated
/// constraint state.
fn write_constrained_python_analysis_study(path: &Path) -> Vec<ParamImportance> {
    let storage = Arc::new(JournalStorage::try_new(path).unwrap());
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .budget(Budget::new_with_trials(4))
        .create(StudyConfig::new("constrained"))
        .unwrap();
    for (x, y) in [(0.0, 1.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)] {
        let mut params = Assignment::new();
        params.insert("x", ParamValue::F64(x));
        params.insert("y", ParamValue::F64(y));
        study
            .enqueue(TrialTemplate::new_with_fixed_params(params))
            .unwrap();
    }
    study
        .optimize(|ctx| {
            let x = ctx.suggest_f64("x", 0.0..=3.0, Scale::Linear)?;
            ctx.suggest_f64("y", 0.0..=1.0, Scale::Linear)?;
            ctx.record_constraints(if x == 0.0 { &[1.0] } else { &[-1.0] })?;
            Ok(x.into())
        })
        .unwrap();
    let snapshot = study.snapshot().unwrap();
    atune_facade::normalized(&importance::param_importances_snapshot(&snapshot, 0).unwrap())
}
