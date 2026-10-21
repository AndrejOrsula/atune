//! Embedded-Python tests — the crate's normal-gate coverage of the FFI.
//!
//! Each test initializes the interpreter with [`crate::init_python`] (which
//! registers `atune` via `append_to_inittab!`, so `import atune` exercises the
//! real module) and runs a Python objective as a code string, the way a user
//! would. Extension-module is off in this build, so libpython is linked and the
//! interpreter runs in-process.
#![allow(clippy::float_cmp, reason = "tests assert exact values")]

use pyo3::prelude::*;
use pyo3::types::PyModule;

mod ask_tell;
mod attrs;
mod categorical;
mod enqueue;
mod frozen_trial;
mod module;
mod online;
mod pbt;
mod population;
mod run_control;
mod samplers;
mod storage;

/// Runs `code` as a fresh module named `name` and returns it for attribute
/// reads. Panics (failing the test) if the code raises.
fn run<'py>(py: Python<'py>, name: &std::ffi::CStr, code: &std::ffi::CStr) -> Bound<'py, PyModule> {
    PyModule::from_code(py, code, c"test.py", name)
        .unwrap_or_else(|error| panic!("python raised:\n{error}"))
}

#[test]
fn python_surface_named_constraints_and_directions() {
    crate::init_python();
    Python::attach(|py| {
        run(py, c"python_surface", c"\
import atune
s = atune.create_study(directions=['minimize', 'maximize'], sampler=atune.samplers.Nsga2(population_size=2))
def objective(t):
    t.set_constraint('10', '2.5')
    t.set_constraint('2', -1)
    t.set_constraint('limit', 0)
    assert t.constraints == {'10': 2.5, '2': -1.0, 'limit': 0.0}
    return [1.0, 2.0]
s.optimize(objective, n_trials=2)
assert s.trials[0].constraints == [-1.0, 2.5, 0.0]
");
    });
}

/// Rebuilding an optimization handle must not erase absent-baseline poisoning
/// while the Python wrapper retains the same sampler object.
#[test]
fn optimize_reuses_the_poisoned_seam_runtime() {
    use atune_facade::sampler::Sampler;
    use atune_facade::scheduler::{NopScheduler, Scheduler};
    use atune_facade::space::{Assignment, Distribution, ParamValue, SpaceSchema};
    use atune_facade::storage::{MemStorage, StateBlob, Storage};
    use atune_facade::trial::{FrozenTrial, TrialMeta};
    use atune_facade::{Error, Result, StudyConfig, StudyView};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct FailsOnceAfterTrial(AtomicBool);

    impl Sampler for FailsOnceAfterTrial {
        fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
            atune_facade::Random::new().infer_relative_space(study)
        }

        fn sample_relative(
            &self,
            study: &StudyView,
            trial: &TrialMeta,
            space: &SpaceSchema,
        ) -> Result<Assignment> {
            atune_facade::Random::new().sample_relative(study, trial, space)
        }

        fn sample_independent(
            &self,
            study: &StudyView,
            trial: &TrialMeta,
            name: &str,
            dist: &Distribution,
        ) -> Result<ParamValue> {
            atune_facade::Random::new().sample_independent(study, trial, name, dist)
        }

        fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
            if !self.0.swap(true, Ordering::SeqCst) {
                return Err(Error::Sampler("injected absent-baseline failure".into()));
            }
            Ok(())
        }

        fn state(&self) -> Result<Option<StateBlob>> {
            Ok(None)
        }

        fn reseed(&self, _seed: u64) {}
    }

    crate::init_python();
    Python::attach(|py| {
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let sampler: Arc<dyn Sampler> = Arc::new(FailsOnceAfterTrial(AtomicBool::new(false)));
        let scheduler: Arc<dyn Scheduler> = Arc::new(NopScheduler::new());
        let inner = atune_facade::Study::builder()
            .storage(Arc::clone(&storage))
            .sampler(Arc::clone(&sampler))
            .scheduler(Arc::clone(&scheduler))
            .create(StudyConfig::new("python-poisoned-seams"))
            .unwrap();
        let study = Bound::new(
            py,
            crate::study::Study::new(
                inner,
                storage,
                sampler,
                scheduler,
                crate::study::HandleSettings::default(),
            ),
        )
        .unwrap();
        let objective = py.eval(c"lambda trial: 0.0", None, None).unwrap();
        let first = study
            .call_method1("optimize", (&objective, 1_usize))
            .expect_err("the initial sampler failure must reach Python");
        assert!(
            first
                .to_string()
                .contains("injected absent-baseline failure")
        );
        let second = study
            .call_method1("optimize", (&objective, 1_usize))
            .expect_err("a rebuilt handle must not reuse a poisoned sampler");
        assert!(second.to_string().contains("seam runtime is poisoned"));
    });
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
states = [t.state for t in study.trials]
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
states = [t.state for t in study.trials]
n_failed = sum(1 for s in states if s == "failed")
"#,
        );
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        let n_failed: usize = module.getattr("n_failed").unwrap().extract().unwrap();
        assert!(raised.contains("boom"), "propagated message was {raised:?}");
        assert!(n_failed >= 1, "the failing trial must be recorded failed");
    });
}

/// A callback failure preserves the original Python exception and traceback
/// after the run finishes, then releases the study for a later optimize call.
#[test]
fn callback_exception_preserves_exception_and_traceback_after_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"callback_exception_continuation",
            cr#"
import atune
study = atune.create_study(seed=0)
objective_trials = []
class CallbackFailure(Exception):
    pass
failure = CallbackFailure("callback boom")
original_traceback = None
def objective(trial):
    objective_trials.append(trial.number)
    return 1.0
def callback(study, trial):
    global original_traceback
    if trial.number == 0:
        try:
            raise failure
        except CallbackFailure as error:
            original_traceback = error.__traceback__
            raise
try:
    study.optimize(objective, n_trials=4, callbacks=[callback])
except CallbackFailure as error:
    propagated = error
    tb = error.__traceback__
    traceback_preserved = False
    while tb is not None:
        if tb is original_traceback:
            traceback_preserved = True
            break
        tb = tb.tb_next
else:
    propagated = None
    traceback_preserved = False
first_run_trials = objective_trials.copy()
study.optimize(objective, n_trials=1)
states = [trial.state for trial in study.trials]
"#,
        );
        let objective_trials: Vec<usize> = module
            .getattr("objective_trials")
            .unwrap()
            .extract()
            .unwrap();
        let first_run_trials: Vec<usize> = module
            .getattr("first_run_trials")
            .unwrap()
            .extract()
            .unwrap();
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        let propagated = module.getattr("propagated").unwrap();
        let failure = module.getattr("failure").unwrap();
        let same_exception = propagated.is(&failure);
        let traceback_preserved: bool = module
            .getattr("traceback_preserved")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(first_run_trials, [0, 1, 2, 3]);
        assert_eq!(objective_trials, [0, 1, 2, 3, 4]);
        assert_eq!(states, vec!["complete".to_owned(); 5]);
        assert!(
            same_exception,
            "the original exception object must be re-raised"
        );
        assert!(
            traceback_preserved,
            "the original traceback must be retained"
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
n_trials = len(study.trials)
has_best = study.best_trial is not None
"#,
        );
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        let has_best: bool = module.getattr("has_best").unwrap().extract().unwrap();
        assert_eq!(n_trials, 20, "four workers must run exactly 20 trials");
        assert!(has_best, "a best trial must exist");
    });
}

/// 8. The pruned-but-returned interaction bug (the must-fix): a study with a real pruning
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
sched = atune.schedulers.Median(n_startup_trials=1, n_min_trials=1)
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
            trial.report(base + float(step), step)
        except atune.Pruned:
            break  # caught: the objective still returns a normal value below
    return 0.0
study.optimize(objective, n_trials=8)
states = [t.state for t in study.trials]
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
        trial.report(x * float(step), step)  # bad x -> high, pruned at a rung
        value = x * float(step)
    return value
study.optimize(objective, n_trials=30)
states = [t.state for t in study.trials]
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

/// `Wilcoxon(alpha=)` is validated when the scheduler is built: a level
/// outside the open interval `(0, 1)` — either endpoint, beyond it, or `NaN` —
/// raises the core error as `atune.AtuneError`, while an interior level builds.
#[test]
fn wilcoxon_refuses_an_alpha_outside_the_open_unit_interval() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"wilcoxon_alpha",
            cr#"
import atune
refused = []
for alpha in [0.0, 1.0, -0.1, 1.1, float("inf"), float("-inf"), float("nan")]:
    try:
        atune.schedulers.Wilcoxon(alpha=alpha)
    except atune.AtuneError as error:
        refused.append(str(error))
accepted = [type(atune.schedulers.Wilcoxon(alpha=a)).__name__ for a in (0.05, 0.5)]
"#,
        );
        let refused: Vec<String> = module.getattr("refused").unwrap().extract().unwrap();
        assert_eq!(
            refused.len(),
            7,
            "every out-of-range alpha is refused: {refused:?}"
        );
        assert!(
            refused.iter().all(|message| message.contains("alpha")),
            "{refused:?}"
        );
        let accepted: Vec<String> = module.getattr("accepted").unwrap().extract().unwrap();
        assert_eq!(accepted, ["Scheduler", "Scheduler"]);
    });
}

/// `param_importance(conditional=True)` scores a parameter that only one branch
/// suggests, which the default PED-ANOVA leaves out.
#[test]
fn conditional_importance_scores_branch_only_parameters() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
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

/// 13. `trials_dataframe()` has the right columns, equal lengths, correct
///     categorical labels, and NaN for a param a trial did not suggest.
#[test]
fn trials_dataframe_has_columns_and_labels() {
    crate::init_python();
    Python::attach(|py| {
        // The dataframe export needs numpy at runtime (probe-and-skip).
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
            std::collections::HashSet::from([12]),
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

/// A pruned multi-objective trial whose last report has the wrong width must
/// fail closed in every objective column. It must not expose the one value it
/// happened to report as a partial objective vector.
#[test]
fn trials_dataframe_nan_fills_every_wrong_width_objective() {
    crate::init_python();
    Python::attach(|py| {
        if py.import("numpy").is_err() {
            eprintln!("skipping trials_dataframe test: numpy is not importable");
            return;
        }
        let module = run(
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
        let module = run(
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

/// A Python reporting read hydrates the same constraint state as core's
/// canonical snapshot. An infeasible trial with the best objective value must
/// not win `best_trial`, `pareto_front`, or the importance population, while
/// `trials`/`get_trials` retain listing semantics while exposing the hydrated
/// constraint state.
fn write_constrained_python_analysis_study(path: &std::path::Path) -> Vec<(String, f64)> {
    let storage = std::sync::Arc::new(atune_facade::storage::JournalStorage::open(path).unwrap());
    let study = atune_facade::Study::builder()
        .storage(
            std::sync::Arc::clone(&storage) as std::sync::Arc<dyn atune_facade::storage::Storage>
        )
        .budget(atune_facade::Budget::trials(4))
        .create(atune_facade::StudyConfig::new("constrained"))
        .unwrap();
    for (x, y) in [(0.0, 1.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)] {
        let mut params = atune_facade::space::Assignment::new();
        params.insert("x", atune_facade::space::ParamValue::F64(x));
        params.insert("y", atune_facade::space::ParamValue::F64(y));
        study
            .enqueue(atune_facade::trial::TrialTemplate::fixed(params))
            .unwrap();
    }
    study
        .optimize(|ctx| {
            let x = ctx.suggest_f64("x", 0.0..=3.0, atune_facade::space::Scale::Linear)?;
            ctx.suggest_f64("y", 0.0..=1.0, atune_facade::space::Scale::Linear)?;
            ctx.record_constraints(if x == 0.0 { &[1.0] } else { &[-1.0] })?;
            Ok(x.into())
        })
        .unwrap();
    let snapshot = study.snapshot().unwrap();
    atune_facade::normalized(
        &atune_facade::importance::param_importances_snapshot(&snapshot, 0).unwrap(),
    )
}

#[test]
fn constrained_python_analysis_uses_the_snapshot_population() {
    crate::init_python();
    let dir = crate::test_support::TempDir::new("py-constrained");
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
        for ((actual_name, actual_value), (expected_name, expected_value)) in
            actual.iter().zip(expected.iter())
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

/// 18b. The callback scheduler remains transparent for fan capability and
/// aligned reports: callbacks still run once per logical (not replicate)
/// terminal trial.
#[test]
fn callbacks_preserve_multi_seed_fan_behavior() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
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
count = len(b.trials)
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

/// `create_study(resource_unit=...)` persists the unit a reopen reads back and
/// refuses a conflicting one, and `optimize(max_resource=...)` stops admitting
/// trials once this call's charge reaches the amount, counted per call on top
/// of what the study already spent.
#[test]
fn resource_unit_persists_and_max_resource_stops_each_call() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"resource_budget",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    for step in range(1, 11):
        trial.report(x * x, step)
    return x * x

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "budget.atj")
study = atune.create_study(direction="minimize", storage=path, name="budget",
                           seed=3, resource_unit="episodes")
unit = study.resource_unit
study.optimize(objective, max_resource=35)
first = (len(study.trials), study.resource_ledger().total)
study.optimize(objective, max_resource=20)
second = (len(study.trials), study.resource_ledger().total)
del study

reopened = atune.create_study(direction="minimize", storage=path, name="budget",
                              seed=3, load_if_exists=True)
reopened_unit = (reopened.resource_unit, reopened.resource_ledger().unit)
del reopened

errors = []
for call in (
    lambda: atune.create_study(direction="minimize", storage=path, name="budget",
                               seed=3, load_if_exists=True, resource_unit="steps"),
    lambda: atune.create_study(resource_unit=""),
    lambda: atune.create_study().optimize(objective, max_resource=0),
):
    try:
        call()
        errors.append("accepted")
    except atune.AtuneError as error:
        errors.append(str(error))

defaults = [atune.create_study(resource_unit=name).resource_unit
            for name in (None, "steps", "walltime", "walltime_ms", "tokens")]
"#,
        );
        let unit: String = module.getattr("unit").unwrap().extract().unwrap();
        assert_eq!(unit, "episodes");
        let first: (usize, u64) = module.getattr("first").unwrap().extract().unwrap();
        assert_eq!(
            first,
            (4, 40),
            "admission stops once the charge reaches 35; the crossing trial finishes"
        );
        let second: (usize, u64) = module.getattr("second").unwrap().extract().unwrap();
        assert_eq!(
            second,
            (6, 60),
            "the second call adds its own 20 on top of the 40 already spent"
        );
        let reopened_unit: (String, String) =
            module.getattr("reopened_unit").unwrap().extract().unwrap();
        assert_eq!(
            reopened_unit,
            ("episodes".to_owned(), "episodes".to_owned()),
            "a reopen without resource_unit= keeps the stored unit"
        );
        let errors: Vec<String> = module.getattr("errors").unwrap().extract().unwrap();
        assert_eq!(errors.len(), 3);
        assert!(
            errors[0].contains("resource_unit=\"steps\"") && errors[0].contains("\"episodes\""),
            "a conflicting unit names both, got {:?}",
            errors[0]
        );
        assert!(errors[1].contains("resource_unit="), "got {:?}", errors[1]);
        assert!(errors[2].contains("max_resource="), "got {:?}", errors[2]);
        let defaults: Vec<String> = module.getattr("defaults").unwrap().extract().unwrap();
        assert_eq!(
            defaults,
            ["steps", "steps", "walltime_ms", "walltime_ms", "tokens"]
        );
    });
}

/// 33. `Trial.number` and `Trial.params` mid-objective — and a
///     categorical read through `Trial.params` has the **same type** as through
///     `FrozenTrial.params`.
///
/// `trial.number` is the identity Optuna objectives use constantly (checkpoint
/// directories, run names, log lines) and had no equivalent at all. `params` is
/// the other half: the configuration the objective has resolved so far. The type
/// assertion is the part that could rot — two resolution rules for one
/// categorical would let `trial.params["n"]` and `best_trial.params["n"]`
/// disagree, which is test 26's categorical-readback defect reintroduced one
/// level down.
#[test]
fn trial_exposes_its_number_and_the_params_it_has_suggested() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"trial_identity",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)

seen_numbers = []
growth = []
inside_types = set()

def objective(trial):
    seen_numbers.append(trial.number)
    # Empty before the first suggest: `params` is what this trial has resolved.
    before = dict(trial.params)
    x = trial.suggest_float("x", -5.0, 5.0)
    after_x = dict(trial.params)
    n = trial.suggest_categorical("n", [16, 32, 64])
    flag = trial.suggest_bool("flag")
    k = trial.suggest_int("k", 1, 4)
    final = dict(trial.params)
    growth.append((len(before), len(after_x), len(final)))
    inside_types.add((type(final["x"]).__name__, type(final["n"]).__name__,
                      type(final["flag"]).__name__, type(final["k"]).__name__))
    # The values are the ones the objective was handed.
    assert after_x["x"] == x, "params must report the value suggest returned"
    assert final["n"] == n and final["flag"] == flag and final["k"] == k
    return x * x

study.optimize(objective, n_trials=4)

shapes = sorted(set(growth))
inside = sorted(inside_types)
frozen = study.best_trial.params
frozen_types = (type(frozen["x"]).__name__, type(frozen["n"]).__name__,
                type(frozen["flag"]).__name__, type(frozen["k"]).__name__)
"#,
        );
        let numbers: Vec<u64> = module.getattr("seen_numbers").unwrap().extract().unwrap();
        assert_eq!(
            numbers,
            [0, 1, 2, 3],
            "the objective sees the per-study trial number"
        );
        let shapes: Vec<Vec<usize>> = module.getattr("shapes").unwrap().extract().unwrap();
        assert_eq!(
            shapes,
            vec![vec![0, 1, 4]],
            "params grows as the objective suggests, and starts empty"
        );
        let inside: Vec<Vec<String>> = module.getattr("inside").unwrap().extract().unwrap();
        let frozen_types: Vec<String> = module.getattr("frozen_types").unwrap().extract().unwrap();
        assert_eq!(inside, vec![vec!["float", "int", "bool", "int"]]);
        assert_eq!(
            frozen_types, inside[0],
            "Trial.params and FrozenTrial.params must resolve a categorical the same way"
        );
    });
}

/// 34. `Study.best_params` and `Study.best_value` — the two
///     accessors in Optuna's own quickstart — and what they answer when there is
///     no best trial.
///
/// The choice pinned here: **`None`**, the same answer
/// [`best_trial`](crate::study::Study) already gives for the same situation,
/// rather than the `ValueError` Optuna raises. A multi-objective study has no
/// single best either, so it answers `None` too and sends the reader to
/// `best_trials`.
#[test]
fn best_params_and_best_value_mirror_the_best_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"best_accessors",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)

# No trial yet: both are None rather than an exception.
empty_params = study.best_params
empty_value = study.best_value

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    n = trial.suggest_categorical("n", [16, 32])
    return (x - 1.0) ** 2 + n

study.optimize(objective, n_trials=8)

params = study.best_params
value = study.best_value
same_as_best_trial = (params == study.best_trial.params
                      and value == study.best_trial.value)
param_types = sorted((name, type(v).__name__) for name, v in params.items())

# A multi-objective study has no single best, so neither has a value.
multi = atune.create_study(direction=["minimize", "minimize"], seed=0)
multi.optimize(lambda t: [t.suggest_float("x", 0.0, 1.0), 1.0], n_trials=4)
multi_params = multi.best_params
multi_value = multi.best_value
n_front = len(multi.best_trials)
"#,
        );
        assert!(
            module.getattr("empty_params").unwrap().is_none(),
            "best_params is None before any trial completes"
        );
        assert!(
            module.getattr("empty_value").unwrap().is_none(),
            "best_value is None before any trial completes"
        );
        assert!(
            module
                .getattr("same_as_best_trial")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "both must agree with best_trial, which is what they are shorthand for"
        );
        let param_types: Vec<(String, String)> =
            module.getattr("param_types").unwrap().extract().unwrap();
        assert_eq!(
            param_types,
            vec![
                ("n".to_owned(), "int".to_owned()),
                ("x".to_owned(), "float".to_owned())
            ],
            "best_params inherits the categorical type rule, so Model(**best_params) is safe"
        );
        assert!(
            module.getattr("multi_params").unwrap().is_none()
                && module.getattr("multi_value").unwrap().is_none(),
            "a multi-objective study has no single best"
        );
        let n_front: usize = module.getattr("n_front").unwrap().extract().unwrap();
        assert!(n_front >= 1, "but it does have a front to read instead");
    });
}

/// 42. `Study.trials` is a **property**, and `get_trials(states=…)`
///     is the filtered read a property cannot be.
///
/// This BITES on the breaking change it pins. `trials` was a *method*, so every
/// migrated `len(study.trials)` measured a bound method — a `TypeError` if you
/// were lucky and a truthy, iterable-looking nothing if you were not. The
/// callability assertion is what keeps a later refactor from quietly turning it
/// back into a method.
#[test]
fn trials_is_a_property_and_get_trials_filters_by_state() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"trials_property",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
count = {"n": 0}

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    count["n"] += 1
    if count["n"] % 3 == 0:
        raise atune.Pruned()
    if count["n"] % 5 == 0:
        raise ValueError("boom")
    return x

try:
    study.optimize(objective, n_trials=9)
except ValueError:
    pass

n_trials = len(study.trials)
is_a_list = isinstance(study.trials, list)
callable_trials = callable(study.trials)

all_states = sorted(t.state for t in study.trials)
complete = study.get_trials(states=["complete"])
pruned = study.get_trials(states=["pruned"])
failed = study.get_trials(states=["failed"])
pair = study.get_trials(states=["pruned", "failed"])
unfiltered = study.get_trials()
numbers = [t.number for t in pair]

def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

typo = outcome(lambda: study.get_trials(states=["COMPLETE"]))
empty = len(study.get_trials(states=[]))
"#,
        );
        let flag = |name: &str| module.getattr(name).unwrap().extract::<bool>().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_trials, 9, "len() over the property is the trial count");
        assert!(flag("is_a_list"), "study.trials is the list itself");
        assert!(
            !flag("callable_trials"),
            "and not a bound method: the old `study.trials()` call form is gone"
        );
        let all_states: Vec<String> = module.getattr("all_states").unwrap().extract().unwrap();
        let counted = |state: &str| all_states.iter().filter(|item| *item == state).count();
        for state in ["complete", "pruned", "failed"] {
            let filtered = module.getattr(state).unwrap().len().unwrap();
            assert_eq!(
                filtered,
                counted(state),
                "get_trials(states=[{state:?}]) must return exactly the {state} trials"
            );
        }
        assert_eq!(
            module.getattr("pair").unwrap().len().unwrap(),
            counted("pruned") + counted("failed"),
            "several states are a union"
        );
        assert_eq!(
            module.getattr("unfiltered").unwrap().len().unwrap(),
            n_trials,
            "no states= is every state"
        );
        let numbers: Vec<u64> = module.getattr("numbers").unwrap().extract().unwrap();
        let mut sorted = numbers.clone();
        sorted.sort_unstable();
        assert_eq!(
            numbers, sorted,
            "and the filtered list stays in number order"
        );
        let typo: String = module.getattr("typo").unwrap().extract().unwrap();
        assert!(
            typo.starts_with("atune-error:")
                && typo.contains("\"complete\"")
                && typo.contains("\"waiting\""),
            "an unknown state must raise and name the valid ones, got {typo:?}"
        );
        assert_eq!(
            module.getattr("empty").unwrap().extract::<usize>().unwrap(),
            0,
            "an explicitly empty states= list is a filter that matches nothing, unlike None"
        );
    });
}

/// 43. A study can be asked about itself: `name`, `direction`,
///     `directions` and `metric_names`, single- and multi-objective.
///
/// Generic code — a logger, a dashboard, an `if study.direction == "minimize"`
/// branch — could not ask any of these before. `direction` **raises** for a
/// multi-objective study rather than answering `None`, because a `None` there
/// would make that very comparison read as "maximize".
#[test]
fn a_study_reports_its_own_name_directions_and_metric_names() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"study_accessors",
            cr#"
import os
import tempfile

import atune

single = atune.create_study(direction="maximize", seed=0, name="single-study")
single_name = single.name
single_direction = single.direction
single_directions = single.directions
single_metrics = single.metric_names

multi = atune.create_study(direction=["minimize", "maximize"], seed=0,
                           name="multi-study", metric_names=["loss", "reward"])
multi_name = multi.name
multi_directions = multi.directions
multi_metrics = multi.metric_names

def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

multi_direction = outcome(lambda: multi.direction)

# The accessors read through storage, so a reopened study answers the same way.
path = os.path.join(tempfile.mkdtemp(), "accessors.atj")
created = atune.create_study(direction="minimize", storage=path, seed=3,
                             name="on-disk", metric_names=["loss"])
del created
reopened = atune.load_study(path)
reopened_name = reopened.name
reopened_direction = reopened.direction
reopened_metrics = reopened.metric_names
"#,
        );
        let text = |name: &str| module.getattr(name).unwrap().extract::<String>().unwrap();
        let list = |name: &str| {
            module
                .getattr(name)
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap()
        };
        assert_eq!(text("single_name"), "single-study");
        assert_eq!(text("single_direction"), "maximize");
        assert_eq!(
            list("single_directions"),
            vec!["maximize".to_owned()],
            "directions is a one-entry list for a single-objective study"
        );
        assert!(
            module.getattr("single_metrics").unwrap().is_none(),
            "metric_names is None when none were declared"
        );
        assert_eq!(text("multi_name"), "multi-study");
        assert_eq!(
            list("multi_directions"),
            vec!["minimize".to_owned(), "maximize".to_owned()],
            "one label per objective, in objective order"
        );
        assert_eq!(
            list("multi_metrics"),
            vec!["loss".to_owned(), "reward".to_owned()]
        );
        let multi_direction = text("multi_direction");
        assert!(
            multi_direction.starts_with("atune-error:") && multi_direction.contains("`directions`"),
            "a multi-objective study has no single direction and must say what to read instead, \
             got {multi_direction:?}"
        );
        assert_eq!(text("reopened_name"), "on-disk", "read back out of storage");
        assert_eq!(text("reopened_direction"), "minimize");
        assert_eq!(list("reopened_metrics"), vec!["loss".to_owned()]);
    });
}

/// Where one replicate segment started: `(trial, replicate, parent step,
/// parent reference)`.
type SegmentStart = (u64, Option<u32>, Option<u64>, Option<String>);

/// `fan_sync_steps` runs a Python fan in segments: each replicate resumes from
/// its own checkpoint after every sync step, and the study reaches the same
/// values as an unsynced one. `load_study` accepts the setting too, and a
/// single-seed study refuses it.
#[test]
fn fan_sync_steps_resume_each_python_replicate_from_its_checkpoint() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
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
