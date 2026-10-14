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

#[test]
fn categorical_labels_preserve_custom_rust_labels_and_selected_index() {
    use atune_facade::space::{CatChoiceValue, CatChoices, Distribution, ParamValue};
    crate::init_python();
    let mut trial = fabricated_trial();
    trial.params = atune_facade::space::Assignment::new();
    trial.distributions.clear();
    trial.params.insert("flag", ParamValue::Cat(1));
    trial.distributions.insert(
        "flag".into(),
        Distribution::cat(
            CatChoices::from_typed([
                ("disabled", CatChoiceValue::Bool(false)),
                ("off", CatChoiceValue::Bool(false)),
            ])
            .unwrap(),
        ),
    );
    Python::attach(|py| {
        let frozen = Py::new(py, crate::frozen::FrozenTrial::new(trial)).unwrap();
        let labels = frozen.bind(py).getattr("categorical_labels").unwrap();
        let flag: (Vec<String>, String) = labels.get_item("flag").unwrap().extract().unwrap();
        assert_eq!(flag, (vec!["disabled".into(), "off".into()], "off".into()));
        let params = frozen.bind(py).getattr("params").unwrap();
        assert!(!params.get_item("flag").unwrap().extract::<bool>().unwrap());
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
            distribution: &Distribution,
        ) -> Result<ParamValue> {
            atune_facade::Random::new().sample_independent(study, trial, name, distribution)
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
n_trials = len(study.trials)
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
    return len(study.trials)

n_qmc = run_single(atune.samplers.Qmc())
n_dehb = run_single(atune.samplers.Dehb(1, 27))
n_cmaes = run_single(atune.samplers.CmaEs(sigma0=0.3))

study = atune.create_study(direction=["minimize", "minimize"],
                           sampler=atune.samplers.Nsga2(population_size=8), seed=2)
def multi(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    return [x, 1.0 - x]
study.optimize(multi, n_trials=16)
n_nsga = len(study.trials)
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

/// `linear_split`, `optuna_bandwidth` and `sharpening` reach the core builder:
/// each, turned on from the earlier default (all six promoted keywords False),
/// drives a full study and changes the seeded trajectory, so a silently
/// ignored keyword fails; the six spelled True are the default, and
/// `sharpening=False` moves the default's trajectory.
#[test]
fn tpe_linear_split_and_bandwidth_keywords_change_the_trajectory() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"tpe_linear_split",
            cr#"
import atune

def params(sampler):
    study = atune.create_study(direction="minimize", sampler=sampler, seed=3)
    study.optimize(lambda t: (t.suggest_float("x", -5.0, 5.0) - 1.0) ** 2, n_trials=14)
    return [tuple(sorted(t.params.items())) for t in study.trials]

promoted = ("multivariate", "discrete_kernels", "log_scoring", "linear_split",
            "optuna_bandwidth", "sharpening")
earlier = {name: False for name in promoted}
legacy = params(atune.samplers.Tpe(**earlier))
linear = params(atune.samplers.Tpe(**{**earlier, "linear_split": True}))
moves = len(linear) == 14 and linear != legacy
bandwidth = params(atune.samplers.Tpe(**{**earlier, "optuna_bandwidth": True}))
moves = moves and len(bandwidth) == 14 and bandwidth != legacy
default = params(atune.samplers.Tpe())
same = params(atune.samplers.Tpe(**{name: True for name in promoted})) == default
moves = moves and same and default != legacy
# Sharpening needs the multivariate kernel and 30 observations to act.
def joint(sampler):
    study = atune.create_study(direction="minimize", sampler=sampler, seed=3)
    study.optimize(lambda t: t.suggest_float("x", -5.0, 5.0) ** 2 + t.suggest_float("y", -5.0, 5.0) ** 2, n_trials=40)
    return [tuple(sorted(t.params.items())) for t in study.trials]

sharp = joint(atune.samplers.Tpe())
plain = joint(atune.samplers.Tpe(sharpening=False))
moves = moves and len(sharp) == 40 and sharp != plain
moves = moves and joint(atune.samplers.Tpe(multivariate=True, sharpening=True)) == sharp
moves = moves and (joint(atune.samplers.Tpe(**{**earlier, "sharpening": True}))
                   == joint(atune.samplers.Tpe(**earlier)))
"#,
        );
        let moves: bool = module.getattr("moves").unwrap().extract().unwrap();
        assert!(moves);
    });
}

/// The sampler and importance keywords of plan tracks 5 and 6: each keyword
/// spelled at its default (True for the promoted ones) reproduces the default
/// trajectory, each other value drives a study, and the QMC seed/scramble
/// pairing raises when misused.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one embedded Python test exercises the related opt-in bindings"
)]
fn opt_in_keywords_bind_and_keep_their_defaults() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"track56_keywords",
            cr#"
import atune

declared = {"x": {"kind": "float", "low": -5.0, "high": 5.0},
            "k": {"kind": "int", "low": 0, "high": 8}}

def params(sampler, n=14, seed=3, space=None):
    # CMA-ES and GP-EI model only a declared space; pass `declared` for them.
    study = atune.create_study(direction="minimize", sampler=sampler, seed=seed,
                               search_space=space)
    def objective(trial):
        x = trial.suggest_float("x", -5.0, 5.0)
        k = trial.suggest_int("k", 0, 8)
        return (x - 1.0) ** 2 + (k - 3) ** 2
    study.optimize(objective, n_trials=n)
    return [tuple(sorted(t.params.items())) for t in study.trials]

tpe_off = params(atune.samplers.Tpe(multivariate=True, discrete_kernels=True,
                                    log_scoring=True, hssp=False, linear_split=True,
                                    optuna_bandwidth=True, sharpening=True)) == params(atune.samplers.Tpe())
qmc_off = (params(atune.samplers.Qmc(qmc_type="sobol", scramble=False, schema_order=True), space=declared)
           == params(atune.samplers.Qmc(), space=declared))
cma_off = params(atune.samplers.CmaEs(use_separable_cma=False, with_margin=False,
                                      active=False, optuna_init=True), space=declared) == params(atune.samplers.CmaEs(), space=declared)
gp_off = params(atune.samplers.GpEi(ard=False, mixed_space=False, constraints=False,
                                    pending_points=False, multi_objective=False,
                                    optuna_search=True),
               n=8, space=declared) == params(atune.samplers.GpEi(), n=8, space=declared)
# The promoted keywords set False restore the earlier defaults, which differ.
legacy_moves = [
    params(atune.samplers.Tpe(multivariate=False, discrete_kernels=False, log_scoring=False,
                              linear_split=False, optuna_bandwidth=False, sharpening=False))
    != params(atune.samplers.Tpe()),
    params(atune.samplers.CmaEs(optuna_init=False), space=declared)
    != params(atune.samplers.CmaEs(), space=declared),
    params(atune.samplers.GpEi(optuna_search=False), space=declared)
    != params(atune.samplers.GpEi(), space=declared),
]
# A declared space switches both samplers from independent to relative draws;
# GP-EI's default search draws its first ten trials independently either way.
cma_relative = params(atune.samplers.CmaEs(), space=declared) != params(atune.samplers.CmaEs())
gp_relative = params(atune.samplers.GpEi(), space=declared) != params(atune.samplers.GpEi())

opt_in = [
    len(params(atune.samplers.Tpe(multivariate=True, discrete_kernels=True, log_scoring=True))),
    len(params(atune.samplers.Qmc(qmc_type="halton"))),
    len(params(atune.samplers.Qmc(scramble=True, seed=7))),
    len(params(atune.samplers.Qmc(qmc_type="halton", schema_order=True))),
    len(params(atune.samplers.CmaEs(active=True, with_margin=True), space=declared)),
    len(params(atune.samplers.CmaEs(use_separable_cma=True, optuna_init=True), space=declared)),
    len(params(atune.samplers.GpEi(ard=True, mixed_space=True, pending_points=True),
               space=declared)),
    len(params(atune.samplers.GpEi(ard=True, optuna_search=True), space=declared)),
    len(params(atune.samplers.Qmc(schema_order=False), space=declared)),
    len(params(atune.samplers.CmaEs(optuna_init=False), space=declared)),
    len(params(atune.samplers.GpEi(optuna_search=False), space=declared)),
]
scrambled_repeat = params(atune.samplers.Qmc(scramble=True, seed=7)) == params(atune.samplers.Qmc(scramble=True, seed=7))
# Each QMC setting changes the points, so a silently ignored keyword fails.
scramble_moves = params(atune.samplers.Qmc(scramble=True, seed=7)) != params(atune.samplers.Qmc())
halton_moves = params(atune.samplers.Qmc(qmc_type="halton")) != params(atune.samplers.Qmc())
schema_order_moves = (params(atune.samplers.Qmc(qmc_type="halton", schema_order=False))
                      != params(atune.samplers.Qmc(qmc_type="halton")))
# Declared out of name order ("x" before "k"), Sobol's dimensions swap too.
sobol_order_moves = (params(atune.samplers.Qmc(schema_order=False), space=declared)
                     != params(atune.samplers.Qmc(), space=declared))

errors = []
for make in (lambda: atune.samplers.Qmc(scramble=True),
             lambda: atune.samplers.Qmc(seed=1),
             lambda: atune.samplers.Qmc(qmc_type="lattice"),
             lambda: atune.samplers.CmaEs(use_separable_cma=True, with_margin=True)):
    try:
        make()
        errors.append(None)
    except atune.AtuneError as exc:
        errors.append(type(exc).__name__)

# A genetic sampler breeds only a declared space; without one every draw is
# the independent uniform fallback and NSGA-III never runs.
unit_xy = {name: {"kind": "float", "low": 0.0, "high": 1.0} for name in ("x", "y")}
study = atune.create_study(directions=["minimize"] * 3,
                           sampler=atune.samplers.Nsga3(population_size=12), seed=2,
                           search_space=unit_xy)
def three(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", 0.0, 1.0)
    return [x, y, 2.0 - x - y]
study.optimize(three, n_trials=30)
n_nsga3 = len(study.trials)
hssp = atune.create_study(directions=["minimize", "minimize"],
                          sampler=atune.samplers.Tpe(hssp=True, n_startup_trials=4), seed=4)
hssp.optimize(lambda t: [t.suggest_float("x", 0.0, 1.0), 1.0 - t.suggest_float("y", 0.0, 1.0)],
              n_trials=12)
n_hssp = len(hssp.trials)
"#,
        );
        for name in [
            "tpe_off",
            "qmc_off",
            "cma_off",
            "gp_off",
            "cma_relative",
            "gp_relative",
            "scrambled_repeat",
            "scramble_moves",
            "halton_moves",
            "schema_order_moves",
            "sobol_order_moves",
        ] {
            let ok: bool = module.getattr(name).unwrap().extract().unwrap();
            assert!(ok, "{name}");
        }
        let legacy_moves: Vec<bool> = module.getattr("legacy_moves").unwrap().extract().unwrap();
        assert_eq!(legacy_moves, [true; 3]);
        let opt_in: Vec<usize> = module.getattr("opt_in").unwrap().extract().unwrap();
        assert_eq!(opt_in, [14; 11]);
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        assert!(
            errors.iter().all(|e| e.as_deref() == Some("AtuneError")),
            "{errors:?}"
        );
        let n_nsga3: usize = module.getattr("n_nsga3").unwrap().extract().unwrap();
        assert_eq!(n_nsga3, 30);
        let n_hssp: usize = module.getattr("n_hssp").unwrap().extract().unwrap();
        assert_eq!(n_hssp, 12);
    });
}

/// The GP-EI and CMA-ES opt-in keywords change a declared-space trajectory, so a
/// keyword the binding silently dropped would fail here.
#[test]
fn gp_and_cma_opt_ins_change_the_trajectory() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"gp_cma_effects",
            cr#"
import atune

space = {"x": {"kind": "float", "low": 0.0, "high": 1.0},
         "y": {"kind": "float", "low": 0.0, "high": 1.0},
         "k": {"kind": "int", "low": 0, "high": 8}}

def params(sampler, objective, n, directions=("minimize",), seed=3):
    study = atune.create_study(directions=list(directions), sampler=sampler, seed=seed,
                               search_space=space)
    study.optimize(objective, n_trials=n)
    return [tuple(sorted(t.params.items())) for t in study.trials]

def constrained(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", 0.0, 1.0)
    trial.suggest_int("k", 0, 8)
    trial.set_constraint("x_cap", x - 0.4)
    return (x - 0.8) ** 2 + (y - 0.5) ** 2

def two(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", 0.0, 1.0)
    trial.suggest_int("k", 0, 8)
    return [x * x + y * y, (x - 1.0) ** 2 + (y - 1.0) ** 2]

def bowl(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", 0.0, 1.0)
    k = trial.suggest_int("k", 0, 8)
    return (x - 0.3) ** 2 + 4.0 * (y - 0.7) ** 2 + (k - 5) ** 2

# On the earlier default search, whose short warmup leaves more modelled trials.
gp_constraints_move = (params(atune.samplers.GpEi(constraints=True, optuna_search=False), constrained, 14)
                       != params(atune.samplers.GpEi(optuna_search=False), constrained, 14))
gp_multi_move = (params(atune.samplers.GpEi(multi_objective=True, optuna_search=False), two, 14,
                        ("minimize", "minimize"))
                 != params(atune.samplers.GpEi(optuna_search=False), two, 14, ("minimize", "minimize")))
cma_default = params(atune.samplers.CmaEs(), bowl, 30)
cma_active_moves = params(atune.samplers.CmaEs(active=True), bowl, 30) != cma_default
cma_margin_moves = params(atune.samplers.CmaEs(with_margin=True), bowl, 30) != cma_default
cma_separable_moves = params(atune.samplers.CmaEs(use_separable_cma=True), bowl, 30) != cma_default
cma_optuna_init_moves = (params(atune.samplers.CmaEs(use_separable_cma=True), bowl, 30)
                         != params(atune.samplers.CmaEs(use_separable_cma=True, optuna_init=False), bowl, 30))
gp_optuna_search_moves = (params(atune.samplers.GpEi(ard=True), bowl, 20)
                          != params(atune.samplers.GpEi(ard=True, optuna_search=False), bowl, 20))
"#,
        );
        for name in [
            "gp_constraints_move",
            "gp_multi_move",
            "cma_active_moves",
            "cma_margin_moves",
            "cma_separable_moves",
            "cma_optuna_init_moves",
            "gp_optuna_search_moves",
        ] {
            let ok: bool = module.getattr(name).unwrap().extract().unwrap();
            assert!(ok, "{name}");
        }
    });
}

/// `Nsga3` and its reference-point keywords change a declared-space
/// multi-objective trajectory, so a binding that built NSGA-II or dropped a
/// keyword would fail here. Without a declared space both genetic samplers fall
/// back to independent uniform draws, so the space is declared.
///
/// NSGA-II and NSGA-III key their breeding streams by name, so the two differ
/// from the first trial; the comparison is made after the first generation,
/// where NSGA-III's rank-only tournament and niching take over. Two `Nsga3`
/// lattices share the breeding stream: the random first generation and the
/// first bred generation (the whole first generation survives, so no niching
/// runs) match, and they part only once survival truncates a pooled generation.
#[test]
fn nsga3_and_its_reference_points_change_the_trajectory() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"nsga3_effects",
            cr#"
import atune

POP = 8
space = {name: {"kind": "float", "low": 0.0, "high": 1.0} for name in ("x", "y", "z")}

def three(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", 0.0, 1.0)
    z = trial.suggest_float("z", 0.0, 1.0)
    g = 1.0 + (z - 0.5) ** 2
    return [g * x * y, g * x * (1.0 - y), g * (1.0 - x)]

def params(sampler, n=5 * POP, seed=3):
    study = atune.create_study(directions=["minimize"] * 3, sampler=sampler, seed=seed,
                               search_space=space)
    study.optimize(three, n_trials=n)
    return [tuple(sorted(t.params.items())) for t in study.trials]

nsga2 = params(atune.samplers.Nsga2(population_size=POP))
nsga3 = params(atune.samplers.Nsga3(population_size=POP))
axes = params(atune.samplers.Nsga3(population_size=POP, dividing_parameter=1))
points = params(atune.samplers.Nsga3(population_size=POP,
                                     reference_points=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                                       [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]))

lengths = [len(nsga2), len(nsga3), len(axes), len(points)]
nsga3_repeats = params(atune.samplers.Nsga3(population_size=POP)) == nsga3
nsga3_moves = nsga3[POP:] != nsga2[POP:]
axes_share_two_generations = axes[:2 * POP] == nsga3[:2 * POP]
points_share_two_generations = points[:2 * POP] == nsga3[:2 * POP]
axes_move = axes[2 * POP:] != nsga3[2 * POP:]
points_move = points[2 * POP:] != nsga3[2 * POP:]
"#,
        );
        let lengths: Vec<usize> = module.getattr("lengths").unwrap().extract().unwrap();
        assert_eq!(lengths, [40; 4]);
        for name in [
            "nsga3_repeats",
            "nsga3_moves",
            "axes_share_two_generations",
            "points_share_two_generations",
            "axes_move",
            "points_move",
        ] {
            let ok: bool = module.getattr(name).unwrap().extract().unwrap();
            assert!(ok, "{name}");
        }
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

/// CMA-ES warm start (`CmaEs(source_trials=...)`) and the auto router's GP
/// cost budget (`Auto(gp_cost_budget=...)`): each drives a study, an unbounded
/// budget reproduces the default `Auto` pick, and the documented calibration
/// matches Rust's `DEFAULT_GP_COST_BUDGET`.
#[test]
fn cma_warm_start_and_auto_cost_budget_bind() {
    assert_eq!(
        atune_facade::auto_sampler::DEFAULT_GP_COST_BUDGET,
        17_301_504,
        "the `Auto` docstring quotes this value"
    );
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"cma_warm_auto_budget",
            cr#"
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    y = trial.suggest_float("y", -5.0, 5.0)
    return (x - 1.0) ** 2 + (y + 2.0) ** 2

source = atune.create_study(direction="minimize", seed=1)
source.optimize(objective, n_trials=30)

space = {name: {"kind": "float", "low": -5.0, "high": 5.0} for name in ("x", "y")}

def params(sampler, n=16, seed=3):
    # CMA-ES and GP-EI model only a declared space.
    study = atune.create_study(direction="minimize", sampler=sampler, seed=seed,
                               search_space=space)
    study.optimize(objective, n_trials=n)
    return [tuple(sorted(t.params.items())) for t in study.trials]

warm = params(atune.samplers.CmaEs(source_trials=source.trials))
cold = params(atune.samplers.CmaEs())
warm_runs = len(warm) == 16
warm_differs = warm != cold
warm_repeat = warm == params(atune.samplers.CmaEs(source_trials=source.trials))
none_is_cold = params(atune.samplers.CmaEs(source_trials=None)) == cold

errors = []
for make in (lambda: atune.samplers.CmaEs(use_separable_cma=True, source_trials=source.trials),
             lambda: atune.samplers.CmaEs(source_trials=[])):
    try:
        make()
        errors.append(None)
    except atune.AtuneError as exc:
        errors.append(type(exc).__name__)

auto_default = params(atune.samplers.Auto(space, n_trials=16))
auto_unbounded = params(atune.samplers.Auto(space, n_trials=16, gp_cost_budget=2**64 - 1))
auto_zero = params(atune.samplers.Auto(space, n_trials=16, gp_cost_budget=0))
unbounded_is_default = auto_unbounded == auto_default
zero_runs = len(auto_zero) == 16
zero_differs = auto_zero != auto_default
"#,
        );
        for name in [
            "warm_runs",
            "warm_differs",
            "warm_repeat",
            "none_is_cold",
            "unbounded_is_default",
            "zero_runs",
            "zero_differs",
        ] {
            let ok: bool = module.getattr(name).unwrap().extract().unwrap();
            assert!(ok, "{name}");
        }
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        assert_eq!(
            errors,
            [Some("AtuneError".into()), Some("AtuneError".into())]
        );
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
states = sorted(s.state for s in study.trials)
errors = [s.error for s in study.trials if s.state == "failed"]
"#,
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        assert_eq!(states, ["complete", "failed", "pruned"]);
        assert_eq!(errors, [Some("boom".to_owned())]);
    });
}

/// A Trial handle is an exact parked-operation identity. A handle from another
/// study cannot retire the real operation, which remains tellable afterwards.
#[test]
fn manual_tell_rejects_wrong_trial_without_losing_the_parked_operation() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"manual_tell_identity",
            cr#"
import atune

left = atune.create_study(direction="minimize", seed=1)
right = atune.create_study(direction="minimize", seed=2)
left_trial = left.ask()
right_trial = right.ask()
left_trial.suggest_float("x", 0.0, 1.0)
right_trial.suggest_float("x", 0.0, 1.0)

message = ""
try:
    left.tell(right_trial, 9.0)
except atune.AtuneError as error:
    message = str(error)

# The rejected handle did not consume either parked operation.
left.tell(left_trial, 1.0)
right.tell(right_trial, 2.0)
left_state = left.trials[0].state
right_state = right.trials[0].state
"#,
        );
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        let left_state: String = module.getattr("left_state").unwrap().extract().unwrap();
        let right_state: String = module.getattr("right_state").unwrap().extract().unwrap();
        assert!(
            message.contains("does not match"),
            "wrong-handle error: {message}"
        );
        assert_eq!(left_state, "complete");
        assert_eq!(right_state, "complete");
    });
}

/// A core terminal validation failure leaves the parked context usable for an
/// exact retry instead of retiring it before durable success.
#[test]
fn failed_manual_tell_keeps_the_operation_retryable() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"manual_tell_retry",
            cr#"
import atune

study = atune.create_study(direction=["minimize", "maximize"], seed=3)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)
message = ""
try:
    study.tell(trial, 1.0)
except atune.AtuneError as error:
    message = str(error)

# Wrong objective arity committed nothing; the same exact handle can retry.
study.tell(trial, [1.0, 2.0])
state = study.trials[0].state
values = study.trials[0].values
"#,
        );
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        let state: String = module.getattr("state").unwrap().extract().unwrap();
        let values: Vec<f64> = module.getattr("values").unwrap().extract().unwrap();
        assert!(message.contains("2 objective"), "arity error: {message}");
        assert_eq!(state, "complete");
        assert_eq!(values, [1.0, 2.0]);
    });
}

/// A parked ask/tell owner is finalized even when Python releases both handles
/// on a thread other than the one that created them. The join is the only
/// synchronization: the reopened `SQLite` file is inspected after that thread has
/// finished, never after a timing-based delay.
#[test]
fn wrong_thread_drop_finalizes_parked_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"wrong_thread_drop",
            cr#"
import atune
import os
import tempfile
import threading

path = os.path.join(tempfile.mkdtemp(), "drop.db")
study = atune.create_study(direction="minimize", storage=path, seed=11)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)

# Transfer the only Python references to the worker. Its join is the
# deterministic ownership hand-off; no sleep is needed.
handles = [study, trial]
study = None
trial = None
def discard_handles():
    handles.pop()  # Trial
    handles.pop()  # Study, with the parked owner
worker = threading.Thread(target=discard_handles)
worker.start()
worker.join()

reopened = atune.load_study(path)
states = [trial.state for trial in reopened.trials]
running = [state for state in states if state == "running"]

# A finalized owner must not leave ask/tell parked on the reopened handle.
next_trial = reopened.ask()
next_trial.suggest_float("x", 0.0, 1.0)
reopened.tell(next_trial, 0.25)
after = [trial.state for trial in reopened.trials]
"#,
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        let running: Vec<String> = module.getattr("running").unwrap().extract().unwrap();
        let after: Vec<String> = module.getattr("after").unwrap().extract().unwrap();
        assert_eq!(states, ["failed"], "dropped parked work is terminalized");
        assert!(running.is_empty(), "no dropped trial may remain Running");
        assert_eq!(after, ["failed", "complete"]);
    });
}

/// Dropping only the Trial on another thread retires the owning Study's parked
/// slot; the same Python Study can ask again without being permanently wedged.
#[test]
fn wrong_thread_trial_drop_allows_same_study_to_continue() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"wrong_thread_trial_drop",
            cr#"
import atune
import threading

study = atune.create_study(direction="minimize", seed=13)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)

handles = [trial]
trial = None
worker = threading.Thread(target=lambda: handles.pop())
worker.start()
worker.join()

next_trial = study.ask()
next_trial.suggest_float("x", 0.0, 1.0)
study.tell(next_trial, 0.25)
states = [trial.state for trial in study.trials]
"#,
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            states,
            ["failed", "complete"],
            "an inactive parked owner must not block the same Study handle"
        );
    });
}

/// A failed terminal validation keeps the exact parked owner retryable, and a
/// successful retry releases it so the next ask can proceed.
#[test]
fn ask_tell_recovery_releases_owner_after_retry() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"ask_tell_recovery_owner",
            cr#"
import atune

study = atune.create_study(direction=["minimize", "maximize"], seed=12)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)
try:
    study.tell(trial, 1.0)  # wrong objective arity; must not consume the owner
except atune.AtuneError as error:
    rejected = str(error)
state_after_rejection = study.trials[0].state

study.tell(trial, [1.0, 2.0])
state_after_retry = study.trials[0].state

# If tell retired the owner before durable success, this ask would report that
# a previous trial is still outstanding or the durable state would stay live.
next_trial = study.ask()
next_trial.suggest_float("x", 0.0, 1.0)
study.tell(next_trial, [2.0, 3.0])
states = [trial.state for trial in study.trials]
"#,
        );
        let rejected: String = module.getattr("rejected").unwrap().extract().unwrap();
        let state_after_rejection: String = module
            .getattr("state_after_rejection")
            .unwrap()
            .extract()
            .unwrap();
        let state_after_retry: String = module
            .getattr("state_after_retry")
            .unwrap()
            .extract()
            .unwrap();
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert!(
            rejected.contains("2 objective"),
            "arity rejection: {rejected}"
        );
        assert_eq!(state_after_rejection, "running");
        assert_eq!(state_after_retry, "complete");
        assert_eq!(states, ["complete", "complete"]);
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
    let path = std::env::temp_dir().join(format!(
        "atune-py-constrained-{}-{}.atj",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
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
    let _ = std::fs::remove_file(path);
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
    trial.report(value, 1)
    return value
study.optimize(objective, n_trials=20)
nodes = study.lineage()
n_forks = sum(1 for node in nodes if node.is_fork)
n_with_parent = sum(1 for node in nodes if node.parent is not None)
n_trials = len(study.trials)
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

/// 19b. Fork nodes carry their fork step, and `Study.recipe` returns the
///      versioned schedule of a fork leaf as a dict.
#[test]
fn pbt_fork_recipes_are_exported() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"pbt_recipe",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           scheduler=atune.schedulers.Pbt(1), seed=7)
count = {"n": 0}
def objective(trial):
    trial.suggest_float("lr", 1e-3, 1.0, log=True)
    trial.record_checkpoint(1, "ckpt")
    n = count["n"]
    count["n"] += 1
    value = float(n % 5)
    trial.report(value, 1)
    return value
study.optimize(objective, n_trials=20)
fork = next(node for node in study.lineage() if node.is_fork)
fork_shape = (fork.fork_step, fork.is_restart, fork.restart)
recipe = study.recipe(fork.number)
header = (recipe["schema"], recipe["version"], recipe["leaf"])
last = recipe["segments"][-1]
last_event = (last["trial"], last["start_step"], last["event"]["kind"])
try:
    study.recipe(999)
    missing = None
except atune.AtuneError as error:
    missing = str(error)
"#,
        );
        let fork_shape: (Option<u64>, bool, Option<String>) =
            module.getattr("fork_shape").unwrap().extract().unwrap();
        assert_eq!(fork_shape, (Some(1), false, None));
        let fork_number: u64 = module
            .getattr("fork")
            .unwrap()
            .getattr("number")
            .unwrap()
            .extract()
            .unwrap();
        let header: (String, u32, u64) = module.getattr("header").unwrap().extract().unwrap();
        assert_eq!(header, ("atune.recipe".to_owned(), 1, fork_number));
        let last_event: (u64, u64, String) =
            module.getattr("last_event").unwrap().extract().unwrap();
        assert_eq!(last_event, (fork_number, 1, "fork".to_owned()));
        let missing: Option<String> = module.getattr("missing").unwrap().extract().unwrap();
        assert!(
            missing.is_some_and(|message| message.contains("999")),
            "an unknown trial number raises AtuneError"
        );
    });
}

/// 19c. The two PBT estimands rank the same top trials as `reevaluate`: the
///      checkpoint estimand hands the objective each trial's latest checkpoint
///      with `evaluation == "checkpoint"`, the recipe estimand hands it the
///      parsed recipe with `evaluation == "recipe"`, and the resource ledger
///      counts every stored stage's replicates.
#[test]
fn pbt_estimands_and_the_resource_ledger_are_exported() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"pbt_estimands",
            cr#"
import atune
study = atune.create_study(direction="minimize", n_test_seeds=2,
                           scheduler=atune.schedulers.Pbt(1), seed=7)
count = {"n": 0}
seen = []
def objective(trial):
    lr = trial.suggest_float("lr", 1e-3, 1.0, log=True)
    if trial.evaluation is not None:
        recipe = trial.recipe
        seen.append((trial.evaluation, trial.parent_checkpoint,
                     None if recipe is None else recipe["schema"]))
        return lr
    trial.record_checkpoint(1, "ckpt")
    n = count["n"]
    count["n"] += 1
    value = float(n % 5)
    trial.report(value, 1)
    return value
study.optimize(objective, n_trials=20)
checkpoints = study.evaluate_checkpoints(objective, top_k=2)
checkpoint_seen = list(seen)
seen.clear()
recipes = study.replay_recipes(objective, top_k=2)
recipe_seen = list(seen)
seen.clear()
reused = study.replay_recipes(objective, top_k=2)
n_reused_calls = len(seen)
shapes = [(type(report).__name__, len(report.entries))
          for report in (checkpoints, recipes, reused)]
same_ranking = ([entry.number for entry in checkpoints.entries]
                == [entry.number for entry in recipes.entries])
ledger = study.resource_ledger()
top = checkpoints.entries[0].number
top_entry = next(entry for entry in ledger.trials if entry.number == top)
ledger_shape = (ledger.unit, len(ledger.trials),
                ledger.total == sum(entry.trained for entry in ledger.trials))
top_evaluations = top_entry.evaluations
top_amounts = (top_entry.trained, top_entry.lineage, top_entry.age,
               top_entry.state == atune.TrialState.COMPLETE)
"#,
        );
        let shapes: Vec<(String, usize)> = module.getattr("shapes").unwrap().extract().unwrap();
        assert_eq!(shapes, vec![("ReevalReport".to_owned(), 2); 3]);
        let same_ranking: bool = module.getattr("same_ranking").unwrap().extract().unwrap();
        assert!(
            same_ranking,
            "both estimands rank the same tune-ranked trials"
        );
        let checkpoint_seen: Vec<(String, Option<String>, Option<String>)> = module
            .getattr("checkpoint_seen")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(
            checkpoint_seen,
            vec![("checkpoint".to_owned(), Some("ckpt".to_owned()), None); 4],
            "top_k * n_test_seeds checkpoint evaluations, each without a recipe"
        );
        let recipe_seen: Vec<(String, Option<String>, Option<String>)> =
            module.getattr("recipe_seen").unwrap().extract().unwrap();
        assert_eq!(
            recipe_seen,
            vec![("recipe".to_owned(), None, Some("atune.recipe".to_owned())); 4],
            "a recipe replay trains afresh from the parsed recipe"
        );
        let n_reused_calls: usize = module.getattr("n_reused_calls").unwrap().extract().unwrap();
        assert_eq!(n_reused_calls, 0, "a stored estimate is reused");

        let ledger_shape: (String, usize, bool) =
            module.getattr("ledger_shape").unwrap().extract().unwrap();
        assert_eq!(ledger_shape, ("steps".to_owned(), 20, true));
        let top_evaluations: std::collections::BTreeMap<String, usize> = module
            .getattr("top_evaluations")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(
            top_evaluations,
            std::collections::BTreeMap::from([
                ("checkpoint".to_owned(), 2),
                ("recipe".to_owned(), 2)
            ])
        );
        let top_amounts: (u64, u64, u64, bool) =
            module.getattr("top_amounts").unwrap().extract().unwrap();
        assert_eq!(top_amounts.1, 1, "every trial's recipe ends at step 1");
        assert!(top_amounts.0 <= top_amounts.1 && top_amounts.2 <= top_amounts.1);
        assert!(top_amounts.3);
    });
}

/// 19d. `Pbt(restart=...)` turns exploits into restarts the child reads from
///      `Trial.restart`, and every misuse of its keywords raises naming the
///      keyword.
#[test]
fn pbt_restarts_are_configurable_and_validated() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"pbt_restart",
            cr#"
import atune
def run(**restart):
    study = atune.create_study(direction="minimize", seed=7,
                               scheduler=atune.schedulers.Pbt(1, **restart))
    count = {"n": 0}
    restarts = []
    def objective(trial):
        trial.suggest_float("lr", 1e-3, 1.0, log=True)
        if trial.restart is not None:
            restarts.append((trial.restart, trial.parent_checkpoint))
        trial.record_checkpoint(1, "ckpt")
        n = count["n"]
        count["n"] += 1
        value = float(n % 5)
        trial.report(value, 1)
        return value
    study.optimize(objective, n_trials=20)
    flags = [node.restart for node in study.lineage() if node.is_restart]
    return restarts, flags
plain, plain_flags = run()
fresh, fresh_flags = run(restart="fresh")
shrunk, shrunk_flags = run(restart="shrink_perturb", shrink=0.5, noise=0.01)
n_plain = len(plain)
fresh_keys = sorted(fresh[0][0])
fresh_shape = (fresh[0][0]["mode"], fresh[0][1], set(fresh_flags))
shrunk_shape = (shrunk[0][0]["mode"], shrunk[0][0]["shrink"],
                shrunk[0][0]["noise"], shrunk[0][1], set(shrunk_flags))
errors = []
for keywords in (dict(restart="shrink_perturb"),
                 dict(restart="shrink_perturb", shrink=0.0, noise=0.1),
                 dict(restart="shrink_perturb", shrink=0.5, noise=-1.0),
                 dict(restart="bogus"),
                 dict(shrink=0.5),
                 dict(restart="fresh", noise=0.1)):
    try:
        atune.schedulers.Pbt(1, **keywords)
        errors.append(None)
    except atune.AtuneError as error:
        errors.append(str(error))
"#,
        );
        let n_plain: usize = module.getattr("n_plain").unwrap().extract().unwrap();
        assert_eq!(n_plain, 0, "the default still forks");
        let fresh_keys: Vec<String> = module.getattr("fresh_keys").unwrap().extract().unwrap();
        assert_eq!(fresh_keys, ["mode", "seed"]);
        let fresh_shape: (
            String,
            Option<String>,
            std::collections::HashSet<Option<String>>,
        ) = module.getattr("fresh_shape").unwrap().extract().unwrap();
        assert_eq!(
            fresh_shape,
            (
                "fresh".to_owned(),
                None,
                std::collections::HashSet::from([Some("fresh".to_owned())])
            )
        );
        let shrunk_shape: (
            String,
            f64,
            f64,
            Option<String>,
            std::collections::HashSet<Option<String>>,
        ) = module.getattr("shrunk_shape").unwrap().extract().unwrap();
        assert_eq!(
            shrunk_shape,
            (
                "shrink_perturb".to_owned(),
                0.5,
                0.01,
                Some("ckpt".to_owned()),
                std::collections::HashSet::from([Some("shrink_perturb".to_owned())])
            )
        );
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        let expected = [
            "needs both shrink= and noise=",
            "shrink= must be in (0, 1], got 0",
            "noise= must be finite and non-negative, got -1",
            "restart= must be None",
            "shrink= applies only to restart=\"shrink_perturb\"",
            "noise= applies only to restart=\"shrink_perturb\"",
        ];
        for (error, expected) in errors.iter().zip(expected) {
            assert!(
                error
                    .as_deref()
                    .is_some_and(|message| message.contains(expected)),
                "expected an error containing {expected:?}, got {error:?}"
            );
        }
        assert_eq!(errors.len(), expected.len());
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
import atune.pb2
assert atune.pb2.InRunPopulation is __import__("atune.pb2", fromlist=["InRunPopulation"]).InRunPopulation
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
n_trials = len(study.trials)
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

/// 25. A second `create_study` on a storage that already holds one
///     **raises**, rather than silently starting a second study whose trials
///     renumber from 0.
///
/// This BITES: before the fix both calls could succeed, so a user following
/// Optuna's own resume idiom (rerun the script, same storage, same name) got a
/// fresh study that looked like a resume until they counted the trials. The
/// assertion is on the **error**; there is deliberately no second study to
/// assert anything about.
#[test]
fn a_second_create_study_on_a_non_empty_storage_raises() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"second_create",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    return x * x

# A real journal file, because ":memory:" opens a *fresh* empty backend on every
# call and so can never be non-empty from a second call's point of view — which
# is exactly why every other test in this file is unaffected by the fix.
tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "dbl.atj")

first = atune.create_study(direction="minimize", storage=path, name="same", seed=0)
first.optimize(objective, n_trials=3)
n_first = len(first.trials)

kind = ""
message = ""
try:
    atune.create_study(direction="minimize", storage=path, name="same", seed=0)
    kind = "accepted"
except atune.AtuneError as error:
    kind = "atune-error"
    message = str(error)
except BaseException as error:
    kind = "other:" + type(error).__name__

# The first study is untouched by the refusal.
n_after = len(first.trials)

# And the same for the SQLite backend, exercising the storage catalog through
# the same binding path rather than relying on backend-specific identity.
db = os.path.join(tmp.name, "dbl.db")
first_db = atune.create_study(direction="minimize", storage=db, seed=0)
first_db.optimize(objective, n_trials=2)
db_kind = ""
try:
    atune.create_study(direction="minimize", storage=db, seed=0)
    db_kind = "accepted"
except atune.AtuneError:
    db_kind = "atune-error"
except BaseException as error:
    db_kind = "other:" + type(error).__name__
"#,
        );
        let n_first: usize = module.getattr("n_first").unwrap().extract().unwrap();
        let n_after: usize = module.getattr("n_after").unwrap().extract().unwrap();
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        assert_eq!(n_first, 3, "the first study runs normally");
        assert_eq!(
            kind, "atune-error",
            "a second create_study must raise AtuneError, got {kind:?}"
        );
        assert!(
            message.contains("already holds a study"),
            "the message must say the storage is taken, got {message:?}"
        );
        // The message names the two ways out, so the assertions
        // are on those: a refusal that does not say what to do instead is how a
        // loud error becomes a support question.
        assert!(
            message.contains("atune.load_study"),
            "the message must name load_study, got {message:?}"
        );
        assert!(
            message.contains("load_if_exists=True"),
            "the message must name load_if_exists=True, got {message:?}"
        );
        assert_eq!(n_after, 3, "the refusal leaves the first study untouched");
        let db_kind: String = module.getattr("db_kind").unwrap().extract().unwrap();
        assert_eq!(
            db_kind, "atune-error",
            "the SQLite backend must refuse a second create_study too, got {db_kind:?}"
        );
    });
}

/// 26. A categorical parameter reads back as the type it was
///     suggested as, through both `best_trial.params` and
///     `trials_dataframe()` — and the two agree.
///
/// This BITES: before the fix `suggest_categorical("n", [16, 32, 64])` handed
/// the objective the `int` `32` and `best_trial.params["n"]` gave back the `str`
/// `'32'`, so `Model(**best_trial.params)` silently received strings.
///
/// The `["1", "2"]` case proves labels are not parsed: tagged scalar payloads
/// preserve the source type, and legacy untagged arrays intentionally decode as
/// strings because their original types cannot be recovered.
#[test]
fn categorical_params_read_back_as_the_type_they_were_suggested_as() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"categorical_types",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
inside = set()
def objective(trial):
    n = trial.suggest_categorical("n", [16, 32, 64])
    opt = trial.suggest_categorical("opt", ["adam", "sgd"])
    lr = trial.suggest_categorical("lr", [0.1, 0.01])
    flag = trial.suggest_categorical("flag", [True, False])
    numeric_str = trial.suggest_categorical("numeric_str", ["1", "2"])
    # What the objective itself sees, for the asymmetry this test is about.
    inside.add((type(n).__name__, type(opt).__name__, type(lr).__name__,
                type(flag).__name__, type(numeric_str).__name__))
    return float(n)
study.optimize(objective, n_trials=12)

params = study.best_trial.params
read_back = (type(params["n"]).__name__, type(params["opt"]).__name__,
             type(params["lr"]).__name__, type(params["flag"]).__name__,
             type(params["numeric_str"]).__name__)
inside_types = sorted(inside)
n_value_is_a_choice = params["n"] in (16, 32, 64)
opt_value_is_a_choice = params["opt"] in ("adam", "sgd")

# The dataframe must resolve the same way, so the two reads cannot disagree.
try:
    import numpy
    df = study.trials_dataframe()
    df_types = sorted({(type(a).__name__, type(b).__name__, type(c).__name__,
                        type(d).__name__, type(e).__name__)
                       for (a, b, c, d, e) in zip(df["param_n"], df["param_opt"],
                                                  df["param_lr"], df["param_flag"],
                                                  df["param_numeric_str"])})
except ImportError:
    df_types = None
"#,
        );
        let inside_types: Vec<Vec<String>> =
            module.getattr("inside_types").unwrap().extract().unwrap();
        let read_back: Vec<String> = module.getattr("read_back").unwrap().extract().unwrap();
        assert_eq!(
            inside_types,
            vec![vec!["int", "str", "float", "bool", "str"]],
            "the objective receives the original Python objects, not converted copies"
        );
        assert_eq!(
            read_back,
            ["int", "str", "float", "bool", "str"],
            "a categorical must read back as its suggested type"
        );
        let n_ok: bool = module
            .getattr("n_value_is_a_choice")
            .unwrap()
            .extract()
            .unwrap();
        let opt_ok: bool = module
            .getattr("opt_value_is_a_choice")
            .unwrap()
            .extract()
            .unwrap();
        assert!(n_ok, "the resolved int must be one of the choices");
        assert!(opt_ok, "a genuine string choice still reads back as itself");
        let df_types: Option<Vec<Vec<String>>> =
            module.getattr("df_types").unwrap().extract().unwrap();
        match df_types {
            Some(rows) => assert_eq!(
                rows,
                vec![vec!["int", "str", "float", "bool", "str"]],
                "trials_dataframe must resolve categoricals exactly as params does"
            ),
            None => eprintln!("skipping the dataframe half: numpy is not importable"),
        }
    });
}

#[test]
fn mixed_categorical_choices_preserve_each_scalar_type() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"mixed_categorical_types",
            cr#"
import atune

choices = [True, 7, 0.5, "01"]
grid = atune.samplers.Grid(search_space={"choice": choices})
study = atune.create_study(direction="minimize", sampler=grid, seed=0)

def objective(trial):
    choice = trial.suggest_categorical("choice", choices)
    return float(choices.index(choice))

study.optimize(objective, n_trials=4)
completed = [trial for trial in study.trials if trial.state == "complete"]
typed_values = sorted(type(trial.params["choice"]).__name__ + ":" + repr(trial.params["choice"])
                      for trial in completed)
distribution_values = sorted(
    type(trial.distributions["choice"]["choices"][index]).__name__ + ":" +
    repr(trial.distributions["choice"]["choices"][index])
    for trial in completed for index in range(len(choices))
)
"#,
        );
        let values: Vec<String> = module.getattr("typed_values").unwrap().extract().unwrap();
        assert_eq!(values, ["bool:True", "float:0.5", "int:7", "str:'01'"]);

        let distributions: Vec<String> = module
            .getattr("distribution_values")
            .unwrap()
            .extract()
            .unwrap();
        let expected = ["bool:True", "float:0.5", "int:7", "str:'01'"];
        assert_eq!(distributions.len(), expected.len() * 4);
        for value in expected {
            assert_eq!(
                distributions
                    .iter()
                    .filter(|seen| seen.as_str() == value)
                    .count(),
                4,
                "every recorded distribution must preserve {value}"
            );
        }
    });
}

#[test]
fn unsupported_categorical_choices_fail_before_schema_write() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"invalid_categorical_types",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
trial = study.ask()
cases = [
    [float("nan")],
    [float("inf")],
    [object()],
    [1 << 100],
    [1, "1"],
]
errors = []
for index, choices in enumerate(cases):
    try:
        trial.suggest_categorical("bad_" + str(index), choices)
    except atune.AtuneError as error:
        errors.append(str(error))
    except BaseException as error:
        errors.append("wrong-error:" + type(error).__name__)
    else:
        errors.append("accepted")

params_empty = not trial.params
distributions_empty = not study.trials[-1].distributions
"#,
        );
        let errors: Vec<String> = module.getattr("errors").unwrap().extract().unwrap();
        assert_eq!(errors.len(), 5);
        assert!(
            errors
                .iter()
                .all(|error| { error != "accepted" && !error.starts_with("wrong-error:") })
        );
        assert!(
            module
                .getattr("params_empty")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            module
                .getattr("distributions_empty")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "invalid choices must not partially persist a distribution"
        );
    });
}

/// 27. A sampler `seed=` **raises**, naming `create_study(seed=)`;
///     the seedless calls still work.
///
/// This BITES: before the fix `atune.samplers.Tpe(seed=7)` — a line thousands of
/// Optuna scripts contain — was accepted and ignored, so those scripts ran and
/// meant something else. An accepted-and-ignored keyword is the same class of
/// defect as a silent semantic difference, not a divergence.
#[test]
fn a_sampler_seed_raises_and_names_the_study_seed() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"sampler_seed",
            cr#"
import atune

def outcome(make):
    try:
        make()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

random_seeded = outcome(lambda: atune.samplers.Random(seed=1))
tpe_seeded = outcome(lambda: atune.samplers.Tpe(seed=1))
random_plain = outcome(lambda: atune.samplers.Random())
tpe_plain = outcome(lambda: atune.samplers.Tpe(n_startup_trials=5))

# The seedless handles still drive a study, so the reproducibility knob that does
# work is demonstrably unaffected.
study = atune.create_study(direction="minimize",
                           sampler=atune.samplers.Tpe(), seed=3)
study.optimize(lambda t: t.suggest_float("x", -1.0, 1.0) ** 2, n_trials=6)
n_trials = len(study.trials)
"#,
        );
        for name in ["random_seeded", "tpe_seeded"] {
            let observed: String = module.getattr(name).unwrap().extract().unwrap();
            assert!(
                observed.starts_with("atune-error:"),
                "{name} must raise AtuneError, got {observed:?}"
            );
            assert!(
                observed.contains("create_study(seed=...)"),
                "{name}'s message must name where determinism lives, got {observed:?}"
            );
        }
        for name in ["random_plain", "tpe_plain"] {
            let observed: String = module.getattr(name).unwrap().extract().unwrap();
            assert_eq!(observed, "accepted", "{name} must still be constructible");
        }
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_trials, 6, "the seedless sampler still drives a study");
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
populations = sorted(atune.pb2.__all__)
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
        let populations: Vec<String> = module.getattr("populations").unwrap().extract().unwrap();
        assert_eq!(populations, ["InRunPopulation", "Ipbt"]);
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
                "LedgerEntry",
                "LineageNode",
                "MaxTrialsCallback",
                "Paused",
                "Pruned",
                "ReevalEntry",
                "ReevalReport",
                "ResourceLedger",
                "Study",
                "StudyDirection",
                "Trial",
                "TrialPruned",
                "TrialState",
                "__version__",
                "create_study",
                "create_trial",
                "load_study",
                "pb2",
                "samplers",
                "schedulers",
            ]
        );
        assert_eq!(
            samplers,
            [
                "Auto", "Carbs", "CmaEs", "Dehb", "GpEi", "Grid", "Nsga2", "Nsga3", "Qmc",
                "Random", "Sampler", "Tpe"
            ]
        );
        assert_eq!(
            schedulers,
            [
                "Asha",
                "Hyperband",
                "Median",
                "Patient",
                "Pb2",
                "Pbt",
                "Percentile",
                "Scheduler",
                "Wilcoxon",
            ]
        );
        assert!(
            create_study_signature.starts_with(
                "(direction=None, *, directions=None, search_space=None, sampler=None"
            ),
            "{create_study_signature}"
        );
        assert_eq!(
            tpe_signature,
            "(*, seed=None, n_startup_trials=10, n_ei_candidates=24, \
                                   gamma=0.25, prior_weight=1.0, constant_liar=True, constraints=False, multivariate=True, discrete_kernels=True, log_scoring=True, hssp=False, linear_split=True, optuna_bandwidth=True, sharpening=True)"
        );
        assert!(
            optimize_doc_starts,
            "pyo3 must keep setting __doc__ from ///"
        );
    });
}

/// 28. `load_study` reopens the one study a journal file holds: the
///     trial numbering **continues** instead of restarting, and the loaded handle
///     runs more trials into the same study.
///
/// This BITES: without `load_study` the binding had no way to reopen a study at
/// all (`create_study` only creates, and refuses a second one), so a
/// Python user could not resume a run — the gap that kept
/// `examples/python/resume.py` from existing.
#[test]
fn load_study_continues_a_journal_backed_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"load_journal",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    return x * x

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "resume.atj")

first = atune.create_study(direction="minimize", storage=path, name="resume", seed=42)
first.optimize(objective, n_trials=5)
n_first = len(first.trials)
first_numbers = [trial.number for trial in first.trials]
# Drop the creating handle: the reopen must depend on the file, not on it.
del first

loaded = atune.load_study(path)
n_loaded = len(loaded.trials)
loaded.optimize(objective, n_trials=4)
numbers = [trial.number for trial in loaded.trials]
n_total = len(numbers)
best_number = loaded.best_trial.number
"#,
        );
        let n_first: usize = module.getattr("n_first").unwrap().extract().unwrap();
        let n_loaded: usize = module.getattr("n_loaded").unwrap().extract().unwrap();
        let numbers: Vec<u64> = module.getattr("numbers").unwrap().extract().unwrap();
        let first_numbers: Vec<u64> = module.getattr("first_numbers").unwrap().extract().unwrap();
        let n_total: usize = module.getattr("n_total").unwrap().extract().unwrap();
        assert_eq!(n_first, 5, "the first handle ran five trials");
        assert_eq!(first_numbers, [0, 1, 2, 3, 4]);
        assert_eq!(
            n_loaded, 5,
            "the loaded handle sees the five trials already in the file"
        );
        assert_eq!(n_total, 9, "four more trials, in the same study");
        assert_eq!(
            numbers,
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            "the numbering continued rather than restarting from 0"
        );
        let best: u64 = module.getattr("best_number").unwrap().extract().unwrap();
        assert!(best < 9, "the best trial is one of the nine");
    });
}

/// 29. The same round trip against a `*.db` `SQLite` file, proving
///     loading uses the storage catalog rather than a backend-specific id.
#[test]
fn load_study_continues_a_sqlite_backed_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"load_sqlite",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    return x * x

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "resume.db")

first = atune.create_study(direction="minimize", storage=path, name="resume", seed=42)
first.optimize(objective, n_trials=3)
del first

loaded = atune.load_study(path, name="resume")
n_before = len(loaded.trials)
loaded.optimize(objective, n_trials=2)
numbers = [trial.number for trial in loaded.trials]
"#,
        );
        let n_before: usize = module.getattr("n_before").unwrap().extract().unwrap();
        let numbers: Vec<u64> = module.getattr("numbers").unwrap().extract().unwrap();
        assert_eq!(n_before, 3, "the SQLite study is found and its trials read");
        assert_eq!(
            numbers,
            [0, 1, 2, 3, 4],
            "trial numbering continues in the SQLite study too"
        );
    });
}

/// 30. `load_study(name=...)` **verifies** the stored name and quotes
///     both names when it disagrees.
///
/// The name is resolved through the storage catalog, then checked against the
/// stored study configuration so mismatches remain explicit and actionable.
#[test]
fn load_study_verifies_the_requested_name() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"load_name_check",
            cr#"
import os
import tempfile
import atune

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "named.atj")
atune.create_study(direction="minimize", storage=path, name="stored", seed=0)

kind = ""
message = ""
try:
    atune.load_study(path, name="wanted")
    kind = "accepted"
except atune.AtuneError as error:
    kind = "atune-error"
    message = str(error)
except BaseException as error:
    kind = "other:" + type(error).__name__

# The matching name, and no name at all, both load.
matched = atune.load_study(path, name="stored") is not None
unnamed = atune.load_study(path) is not None
"#,
        );
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        assert_eq!(
            kind, "atune-error",
            "a name mismatch must raise, got {kind:?}"
        );
        assert!(
            message.contains("\"stored\"") && message.contains("\"wanted\""),
            "the message must quote both names, got {message:?}"
        );
        assert!(
            module
                .getattr("matched")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            module
                .getattr("unnamed")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );

        // Atomic catalog creation bypasses `StudyBuilder::create`, so the
        // binding itself must persist the scheduler marker that another
        // process (notably CLI ask/tell) uses to reject ambiguous composition.
        let path: String = module.getattr("path").unwrap().extract().unwrap();
        let storage = atune_facade::storage::JournalStorage::open(path).unwrap();
        let id = match atune_facade::atune_core::study::StudyLocator::new(&storage)
            .load_only()
            .unwrap()
        {
            atune_facade::atune_core::study::StudyLoadOutcome::Loaded(id) => id,
            outcome => panic!("Python-created study must be uniquely locatable: {outcome:?}"),
        };
        let config = atune_facade::storage::Storage::study_config(&storage, id).unwrap();
        assert_eq!(
            config.scheduler_capability(),
            Some(atune_facade::atune_core::scheduler::ScriptedSchedulerCapability::Nop)
        );
    });
}

/// 31. `load_study` on a storage that holds no study raises the
///     "no study yet" error — including `":memory:"`, which is always empty on
///     open.
///
/// The wording follows `atune_cli`'s own `no_study_yet`, so the CLI and the
/// binding say the same thing about the same situation. `":memory:"` is the
/// interesting case: it opens a *fresh* backend on every call, so a
/// `load_study(":memory:")` can never find anything and must say so rather than
/// hand back an empty study that silently starts from zero.
#[test]
fn load_study_on_an_empty_storage_says_there_is_no_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"load_empty",
            cr#"
import os
import tempfile
import atune

def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

tmp = tempfile.TemporaryDirectory()
missing = os.path.join(tmp.name, "absent.atj")

in_memory = outcome(lambda: atune.load_study(":memory:"))
absent = outcome(lambda: atune.load_study(missing))
"#,
        );
        for name in ["in_memory", "absent"] {
            let observed: String = module.getattr(name).unwrap().extract().unwrap();
            assert!(
                observed.starts_with("atune-error:"),
                "{name} must raise AtuneError, got {observed:?}"
            );
            assert!(
                observed.contains("no study in"),
                "{name}'s message must say there is no study yet, got {observed:?}"
            );
            assert!(
                observed.contains("create_study"),
                "{name}'s message must say what to do instead, got {observed:?}"
            );
        }
    });
}

/// 32. `create_study(load_if_exists=True)` loads the study that is
///     already there — and still verifies its name.
///
/// This is the Optuna resume idiom: rerun the same script against the same
/// storage. Without the keyword the second run raises (test 25), which is loud but
/// still not a resume.
#[test]
fn create_study_load_if_exists_reopens_instead_of_raising() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"load_if_exists",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    return x * x

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "idem.atj")

def run_segment():
    study = atune.create_study(direction="minimize", storage=path, name="idem",
                               seed=7, load_if_exists=True)
    study.optimize(objective, n_trials=3)
    return len(study.trials)

first = run_segment()
second = run_segment()

# The name is still checked on the load path.
kind = ""
try:
    atune.create_study(direction="minimize", storage=path, name="other",
                       seed=7, load_if_exists=True)
    kind = "accepted"
except atune.AtuneError:
    kind = "atune-error"
except BaseException as error:
    kind = "other:" + type(error).__name__
"#,
        );
        let first: usize = module.getattr("first").unwrap().extract().unwrap();
        let second: usize = module.getattr("second").unwrap().extract().unwrap();
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        assert_eq!(first, 3, "the first run creates the study");
        assert_eq!(
            second, 6,
            "the second run loads it and continues, rather than restarting or raising"
        );
        assert_eq!(
            kind, "atune-error",
            "load_if_exists must still verify the name, got {kind:?}"
        );
    });
}

/// `atune.schedulers.Pb2` drives a study's exploits with and without the opt-in
/// settings, replays a fixed seed, and raises on invalid keywords naming them.
#[test]
fn pb2_scheduler_forks_replays_and_validates() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"pb2_scheduler",
            cr#"
import atune
def run(**keywords):
    study = atune.create_study(direction="minimize", seed=11,
                               scheduler=atune.schedulers.Pb2(1, **keywords))
    count = {"n": 0}
    def objective(trial):
        lr = trial.suggest_float("lr", 1e-3, 1.0, log=True)
        trial.suggest_float("gamma", 0.9, 0.999)
        trial.record_checkpoint(1, "ckpt")
        n = count["n"]
        count["n"] += 1
        value = float(n % 6) + lr
        trial.report(value, 1)
        return value
    study.optimize(objective, n_trials=24)
    forks = sum(1 for node in study.lineage() if node.is_fork)
    return forks, [sorted(t.params.items()) for t in study.trials]
fixes = dict(estimated_noise=True, round_time=True, segments=True,
             start_fitness=True, sibling_diversity=True, trust_region=0.2)
plain_forks, plain_params = run()
fixed_forks, fixed_params = run(**fixes)
replayed = run(**fixes)[1] == fixed_params
errors = []
for keywords in (dict(start_fitness=True),
                 dict(trust_region=0.0),
                 dict(trust_region=1.5),
                 dict(candidates=0),
                 dict(beta=-1.0),
                 dict(tie_break="bogus"),
                 dict(horizon=0),
                 dict(restart="shrink_perturb")):
    try:
        atune.schedulers.Pb2(1, **keywords)
        errors.append(None)
    except atune.AtuneError as error:
        errors.append(str(error))
"#,
        );
        let plain_forks: usize = module.getattr("plain_forks").unwrap().extract().unwrap();
        let fixed_forks: usize = module.getattr("fixed_forks").unwrap().extract().unwrap();
        assert!(plain_forks > 0, "the default PB2 exploits");
        assert!(fixed_forks > 0, "PB2 with every setting exploits");
        let replayed: bool = module.getattr("replayed").unwrap().extract().unwrap();
        assert!(replayed, "a fixed seed replays the same trials");
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        let named = [
            "segments=True",
            "trust_region=",
            "trust_region=",
            "candidates=",
            "beta=",
            "tie_break",
            "horizon",
            "shrink=",
        ];
        for (error, keyword) in errors.iter().zip(named) {
            let message = error.as_deref().unwrap_or("accepted");
            assert!(message.contains(keyword), "{keyword}: got {message:?}");
        }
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

/// Concurrent Python callers racing on one durable storage have exactly one
/// creator. The catalog operation is the binding's identity boundary; a
/// check-then-create implementation can let both callers pass the empty check.
#[test]
fn concurrent_create_has_one_winner() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"concurrent_create",
            cr#"
import os
import tempfile
import threading
import atune

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "race.atj")
barrier = threading.Barrier(2)
results = []

def create():
    barrier.wait()
    try:
        atune.create_study(storage=path, name="race", seed=3)
        results.append("created")
    except atune.AtuneError as error:
        results.append(str(error))

threads = [threading.Thread(target=create) for _ in range(2)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()

n_created = results.count("created")
n_occupied = sum("already holds a study" in result for result in results)
"#,
        );
        let n_created: usize = module.getattr("n_created").unwrap().extract().unwrap();
        let n_occupied: usize = module.getattr("n_occupied").unwrap().extract().unwrap();
        assert_eq!(n_created, 1, "exactly one caller may create: {module:?}");
        assert_eq!(
            n_occupied, 1,
            "the losing caller must observe Occupied: {module:?}"
        );
    });
}

/// The exact private operation used by `create_study` has one winner when two
/// binding callers race on the same shared catalog.
#[test]
fn binding_catalog_create_is_atomic_across_threads() {
    use std::sync::{Arc, Barrier};

    let storage = Arc::new(atune_facade::MemStorage::new());
    let barrier = Arc::new(Barrier::new(2));
    let results = std::thread::scope(|scope| {
        let first_storage = Arc::clone(&storage);
        let first_barrier = Arc::clone(&barrier);
        let first = scope.spawn(move || {
            first_barrier.wait();
            crate::create_if_empty(
                first_storage.as_ref(),
                atune_facade::StudyConfig::new("race"),
            )
        });
        let second_storage = Arc::clone(&storage);
        let second_barrier = Arc::clone(&barrier);
        let second = scope.spawn(move || {
            second_barrier.wait();
            crate::create_if_empty(
                second_storage.as_ref(),
                atune_facade::StudyConfig::new("race"),
            )
        });
        [first.join().unwrap(), second.join().unwrap()]
    });
    let created = results
        .iter()
        .filter(|result| {
            matches!(
                result,
                Ok(atune_facade::atune_core::study::StudyCreateOutcome::Created(_))
            )
        })
        .count();
    let occupied = results
        .iter()
        .filter(|result| {
            matches!(
                result,
                Ok(atune_facade::atune_core::study::StudyCreateOutcome::Occupied)
            )
        })
        .count();
    assert_eq!(
        created, 1,
        "exactly one catalog caller creates: {results:?}"
    );
    assert_eq!(
        occupied, 1,
        "the other catalog caller observes Occupied: {results:?}"
    );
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

/// 35. The `Grid` sampler drives a study: every point of the space
///     exactly once, in mixed-radix order with the last axis varying fastest,
///     and the study **stops** when the grid is exhausted.
///
/// The facade re-exported `Grid` and the Python module did not register it, while
/// the corpus's shipped-scope row claimed it did — so this test is also what
/// makes that claim true.
#[test]
fn the_grid_sampler_enumerates_the_space_it_is_given() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"grid_sampler",
            cr#"
import atune

OPTS = ["adam", "sgd"]
SIZES = [16, 32, 64]

grid = atune.samplers.Grid(search_space={"opt": OPTS, "n": SIZES})
study = atune.create_study(direction="minimize", sampler=grid, seed=0, name="grid")

def objective(trial):
    opt = trial.suggest_categorical("opt", OPTS)
    n = trial.suggest_categorical("n", SIZES)
    return float(n)

# More trials than the grid has points: the run stops with the grid, it does not
# fail and it does not repeat.
study.optimize(objective, n_trials=10)

done = [t for t in study.trials if t.state == "complete"]
points = [(t.params["opt"], t.params["n"]) for t in done]
states = sorted({t.state for t in study.trials})
"#,
        );
        let points: Vec<(String, i64)> = module.getattr("points").unwrap().extract().unwrap();
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            points,
            vec![
                ("adam".to_owned(), 16),
                ("adam".to_owned(), 32),
                ("adam".to_owned(), 64),
                ("sgd".to_owned(), 16),
                ("sgd".to_owned(), 32),
                ("sgd".to_owned(), 64),
            ],
            "the grid is walked once each, last axis fastest"
        );
        assert_eq!(
            states,
            ["complete", "failed"],
            "exhaustion stops the study normally, while the durable record that discovered it is \
             terminalized with the reason instead of remaining a waiting ghost"
        );
    });
}

/// 36. `Study.enqueue` makes the enqueued configuration the next
///     trial's parameters, ahead of anything the sampler would have drawn.
///
/// The warm-start verb Optuna spells `enqueue_trial`. The bug this pins is
/// subtle and was found while writing it: the template queue belongs to the
/// **handle**, and `optimize` runs on a freshly `load`ed one — so a template
/// pushed onto the creating handle's queue would never be consumed, and the
/// enqueued configuration would be silently ignored.
#[test]
fn enqueue_fixes_the_next_trials_parameters() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"enqueue_config",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
study.enqueue({"x": 0.125, "k": 3, "flag": True})
study.enqueue({"x": -0.5, "k": 1, "flag": False})

seen = []

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    k = trial.suggest_int("k", 1, 4)
    flag = trial.suggest_bool("flag")
    seen.append((x, k, flag))
    return x * x

study.optimize(objective, n_trials=5)
first_two = seen[:2]

# A categorical goes in as its label, resolved against the choices the study has
# already recorded; an unknown parameter's choices cannot be resolved and say so.
def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

cat_study = atune.create_study(direction="minimize", seed=0)
def cat_objective(trial):
    opt = trial.suggest_categorical("opt", ["adam", "sgd"])
    return 1.0 if opt == "adam" else 0.0
cat_study.optimize(cat_objective, n_trials=4)
cat_accepted = outcome(lambda: cat_study.enqueue({"opt": "sgd"}))
cat_study.optimize(cat_objective, n_trials=1)
enqueued_choice = cat_study.trials[4].params["opt"]

unknown = outcome(lambda: cat_study.enqueue({"never_seen": "x"}))
not_a_choice = outcome(lambda: cat_study.enqueue({"opt": "rmsprop"}))

"#,
        );
        let first_two: Vec<(f64, i64, bool)> =
            module.getattr("first_two").unwrap().extract().unwrap();
        assert_eq!(
            first_two,
            vec![(0.125, 3, true), (-0.5, 1, false)],
            "the two enqueued configurations are the first two trials, in FIFO order"
        );
        let cat_accepted: String = module.getattr("cat_accepted").unwrap().extract().unwrap();
        assert_eq!(cat_accepted, "accepted", "a known categorical enqueues");
        let choice: String = module
            .getattr("enqueued_choice")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(choice, "sgd", "and it is what the next trial evaluates");
        let unknown: String = module.getattr("unknown").unwrap().extract().unwrap();
        assert!(
            unknown.starts_with("atune-error:") && unknown.contains("no recorded choices"),
            "a categorical the study has never seen must say so, got {unknown:?}"
        );
        let not_a_choice: String = module.getattr("not_a_choice").unwrap().extract().unwrap();
        assert!(
            not_a_choice.starts_with("atune-error:") && not_a_choice.contains("recorded choices"),
            "a label outside the choice set must name the choices, got {not_a_choice:?}"
        );
    });
}

/// Callback enqueue is visible to the next ask of the same optimize run and
/// keeps FIFO order with the template that was already waiting.
#[test]
fn callback_enqueue_reaches_the_next_trial_of_the_active_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"callback_enqueue_active_run",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
seen = []

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    seen.append((trial.number, x))
    return x

def callback(current, trial):
    if trial.number == 0:
        current.enqueue({"x": 0.123})

study.optimize(objective, n_trials=2, callbacks=[callback])
active_values = seen[:]
"#,
        );
        let active_values: Vec<(u64, f64)> =
            module.getattr("active_values").unwrap().extract().unwrap();
        assert_eq!(
            active_values.len(),
            2,
            "the requested run must make two asks"
        );
        assert_eq!(active_values[0].0, 0, "the first trial keeps its number");
        assert_eq!(active_values[1], (1, 0.123));
    });
}

/// A nested optimize is rejected without resetting the outer run's stop flag;
/// the slot is released so a later optimize starts normally.
#[test]
fn nested_optimize_is_rejected_without_clearing_outer_stop() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"nested_optimize_guard",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
outer = []
inner = []
nested_error = ""

def inner_objective(trial):
    inner.append(trial.number)
    return trial.suggest_float("x", 0.0, 1.0)

def outer_objective(trial):
    outer.append(trial.number)
    global nested_error
    if len(outer) == 1:
        study.stop()
        try:
            study.optimize(inner_objective, n_trials=1)
        except atune.AtuneError as error:
            nested_error = str(error)
    return trial.suggest_float("x", 0.0, 1.0)

study.optimize(outer_objective, n_trials=3)
after_outer = len(study.trials)
study.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=1)
after_followup = len(study.trials)
"#,
        );
        let outer: Vec<u64> = module.getattr("outer").unwrap().extract().unwrap();
        let inner: Vec<u64> = module.getattr("inner").unwrap().extract().unwrap();
        let nested_error: String = module.getattr("nested_error").unwrap().extract().unwrap();
        assert_eq!(outer, [0]);
        assert!(inner.is_empty(), "the nested run must not start a trial");
        assert!(
            nested_error.contains("already running"),
            "nested optimize must report the active-run error: {nested_error:?}"
        );
        assert_eq!(
            module
                .getattr("after_outer")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1
        );
        assert_eq!(
            module
                .getattr("after_followup")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            2,
            "a later optimize must acquire a fresh run slot"
        );
    });
}

/// Stopping or failing a run consumes only the issued template; later entry
/// points retain the rest of the shared in-process FIFO queue.
#[test]
fn queue_retains_unconsumed_templates_after_stop_and_error() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"queue_retention",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
seen = []
study.enqueue({"x": 0.11})
study.enqueue({"x": 0.22})

def stop_objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    seen.append(x)
    study.stop()
    return x

study.optimize(stop_objective, n_trials=10)

def normal_objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    seen.append(x)
    return x

study.optimize(normal_objective, n_trials=1)
study.enqueue({"x": 0.33})
study.enqueue({"x": 0.44})

def failing_objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    seen.append(x)
    raise ValueError("expected failure")

try:
    study.optimize(failing_objective, n_trials=1)
except ValueError:
    pass
study.optimize(normal_objective, n_trials=1)

study.enqueue({"x": 0.55})
trial = study.ask()
manual_value = trial.suggest_float("x", 0.0, 1.0)
study.tell(trial, manual_value)
"#,
        );
        let seen: Vec<f64> = module.getattr("seen").unwrap().extract().unwrap();
        assert_eq!(seen[0], 0.11);
        assert_eq!(seen[1], 0.22);
        assert_eq!(seen[2], 0.33);
        assert_eq!(seen[3], 0.44);
        assert_eq!(
            module
                .getattr("manual_value")
                .unwrap()
                .extract::<f64>()
                .unwrap(),
            0.55
        );
    });
}

/// Re-evaluation owns the same active-run slot: it cannot start inside an
/// optimize objective, then releases it for a later legitimate call.
#[test]
fn reevaluate_reentry_is_rejected_and_the_slot_is_released() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"reevaluate_guard",
            cr#"
import atune

study = atune.create_study(direction="minimize", n_test_seeds=1, seed=0)
nested_error = ""

def inner_objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)

def outer_objective(trial):
    global nested_error
    try:
        study.reevaluate(inner_objective, top_k=1)
    except atune.AtuneError as error:
        nested_error = str(error)
    return trial.suggest_float("x", 0.0, 1.0)

study.optimize(outer_objective, n_trials=1)
report = study.reevaluate(inner_objective, top_k=1)
"#,
        );
        let nested_error: String = module.getattr("nested_error").unwrap().extract().unwrap();
        assert!(nested_error.contains("already running"), "{nested_error:?}");
        assert_eq!(
            module
                .getattr("report")
                .unwrap()
                .getattr("best")
                .unwrap()
                .extract::<u64>()
                .unwrap(),
            0
        );
    });
}

#[test]
fn enqueue_matches_categorical_label_and_scalar_type() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"enqueue_categorical_type",
            cr#"
import atune

def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    return "accepted"

# A categorical integer remains a Cat index; enqueue must not classify it as an
# ordinary integer parameter.
num_study = atune.create_study(direction="minimize", seed=0)
def num_objective(trial):
    return float(trial.suggest_categorical("n", [16, 32]))
num_study.optimize(num_objective, n_trials=2)
numeric_accepted = outcome(lambda: num_study.enqueue({"n": 32}))
num_study.optimize(num_objective, n_trials=1)
numeric_choice = num_study.trials[2].params["n"]

# The integer 1 and string "1" share a label but not a payload. No label parsing
# may let the integer match the recorded string choice.
string_study = atune.create_study(direction="minimize", seed=0)
def string_objective(trial):
    return float(trial.suggest_categorical("s", ["1", "2"]))
string_study.optimize(string_objective, n_trials=2)
numeric_does_not_match_string = outcome(lambda: string_study.enqueue({"s": 1}))
string_accepted = outcome(lambda: string_study.enqueue({"s": "1"}))
"#,
        );
        assert_eq!(
            module
                .getattr("numeric_accepted")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "accepted"
        );
        assert_eq!(
            module
                .getattr("numeric_choice")
                .unwrap()
                .extract::<i64>()
                .unwrap(),
            32
        );
        let wrong_type = module
            .getattr("numeric_does_not_match_string")
            .unwrap()
            .extract::<String>()
            .unwrap();
        assert!(wrong_type.starts_with("atune-error:"), "{wrong_type}");
        assert_eq!(
            module
                .getattr("string_accepted")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "accepted"
        );
    });
}

/// A fabricated core trial with known timestamps, multi-objective intermediates
/// and one distribution of each kind.
///
/// The `FrozenTrial` record accessors cannot be pinned exactly by a real run: its timestamps
/// come from the wall clock, and its intermediates cannot carry more than one
/// value because `Trial.report` takes a single float. So the record is built from
/// core's own public data and read back through the pyclass, which is the very
/// path a user's `study.trials[i]` takes.
///
/// Created at 2023-11-14T22:13:20.123Z and finished 1500 ms later; the `.123` is
/// the millisecond a `millis / 1000` float division would round away.
fn fabricated_trial() -> atune_facade::trial::FrozenTrial {
    use std::collections::BTreeMap;

    use atune_facade::id::{StudyId, TrialId, TrialNumber};
    use atune_facade::space::Distribution;

    let mut core = atune_facade::trial::FrozenTrial::new(
        TrialId::new(1),
        TrialNumber::new(0),
        StudyId::new(0),
        1_700_000_000_123,
    );
    core.state = atune_facade::trial::TrialState::Complete;
    core.finished_at_millis = Some(1_700_000_001_623);
    core.values = Some(vec![0.25, 0.75]);
    // Deliberately out of step order, and with one step reported twice.
    core.intermediates = vec![
        (20, vec![0.4, 0.6]),
        (10, vec![0.7, 0.3]),
        (20, vec![0.5, 0.5]),
    ];
    let mut distributions = BTreeMap::new();
    distributions.insert(
        "lr".to_owned(),
        Distribution::float_log(1e-5, 1e-1).unwrap(),
    );
    distributions.insert("n".to_owned(), Distribution::int_step(2, 8, 2).unwrap());
    distributions.insert(
        "opt".to_owned(),
        Distribution::cat_labels(["adam", "sgd"]).unwrap(),
    );
    distributions.insert("amp".to_owned(), Distribution::Bool);
    core.distributions = distributions;
    core
}

/// `FrozenTrial.constraints` is an optional typed list: a declared vector
/// survives the Python boundary, while an empty vector means undeclared.
#[test]
fn frozen_trial_constraints_are_typed_and_optional() {
    crate::init_python();
    Python::attach(|py| {
        let mut constrained = fabricated_trial();
        constrained.constraints = vec![1.0, -0.5];
        let constrained = Bound::new(py, crate::frozen::FrozenTrial::new(constrained)).unwrap();
        let undeclared =
            Bound::new(py, crate::frozen::FrozenTrial::new(fabricated_trial())).unwrap();
        let module = run(
            py,
            c"frozen_constraints",
            c"
def inspect(constrained, undeclared):
    return (
        constrained.constraints,
        undeclared.constraints,
        type(constrained.constraints).__name__,
    )
",
        );
        let seen = module
            .getattr("inspect")
            .unwrap()
            .call1((&constrained, &undeclared))
            .unwrap();
        let (constraints, empty, type_name): (Option<Vec<f64>>, Option<Vec<f64>>, String) =
            seen.extract().unwrap();
        assert_eq!(constraints, Some(vec![1.0, -0.5]));
        assert_eq!(empty, None);
        assert_eq!(type_name, "list");
    });
}

/// 37. `datetime_start`, `datetime_complete` and `duration` are real
///     `datetime` objects: aware UTC, millisecond-exact, and `duration` **is**
///     the difference of the other two.
///
/// It BITES on the two ways a hand-rolled conversion goes wrong: a millisecond
/// dropped by a `millis / 1000` float division, and a naive `datetime` that
/// invites a local-time reading of an instant that is UTC.
#[test]
fn frozen_trial_timestamps_are_aware_utc_datetimes_and_duration_is_their_difference() {
    crate::init_python();
    Python::attach(|py| {
        let frozen = Bound::new(py, crate::frozen::FrozenTrial::new(fabricated_trial())).unwrap();
        let module = run(
            py,
            c"frozen_times",
            cr#"
import datetime

def inspect(trial):
    return {
        "start_iso": trial.datetime_start.isoformat(),
        "complete_iso": trial.datetime_complete.isoformat(),
        "aware": trial.datetime_start.tzinfo is datetime.timezone.utc,
        "is_datetime": isinstance(trial.datetime_start, datetime.datetime),
        "is_timedelta": isinstance(trial.duration, datetime.timedelta),
        "duration_seconds": trial.duration.total_seconds(),
        "consistent": trial.duration == trial.datetime_complete - trial.datetime_start,
    }
"#,
        );
        let seen = module
            .getattr("inspect")
            .unwrap()
            .call1((&frozen,))
            .unwrap();
        let text = |key: &str| seen.get_item(key).unwrap().extract::<String>().unwrap();
        let flag = |key: &str| seen.get_item(key).unwrap().extract::<bool>().unwrap();
        assert_eq!(
            text("start_iso"),
            "2023-11-14T22:13:20.123000+00:00",
            "the millisecond must survive the conversion"
        );
        assert_eq!(text("complete_iso"), "2023-11-14T22:13:21.623000+00:00");
        assert!(
            flag("aware"),
            "tzinfo is datetime.timezone.utc, not None — a naive value would read as local time"
        );
        assert!(
            flag("is_datetime") && flag("is_timedelta"),
            "the objects Python's own datetime module makes, not integers dressed up as compatible"
        );
        assert_eq!(
            seen.get_item("duration_seconds")
                .unwrap()
                .extract::<f64>()
                .unwrap(),
            1.5,
            "1500 ms between the two timestamps"
        );
        assert!(
            flag("consistent"),
            "duration must *be* complete - start, not merely non-None"
        );
    });
}

/// 38. `last_step` is the largest step, and a multi-objective
///     trial's `intermediate_values` keeps every component.
///
/// The fabricated reports are out of order and repeat step 20, which is what
/// separates "the largest step" from "the last report" and shows the one thing
/// the dict cannot do that the list can.
#[test]
fn last_step_is_the_largest_and_intermediate_values_keeps_every_component() {
    crate::init_python();
    Python::attach(|py| {
        let frozen = Bound::new(py, crate::frozen::FrozenTrial::new(fabricated_trial())).unwrap();
        let module = run(
            py,
            c"frozen_steps",
            cr#"
def inspect(trial):
    return {
        "last_step": trial.last_step,
        "values": list(trial.intermediate_values.items()),
        "list_form": trial.intermediates,
    }
"#,
        );
        let seen = module
            .getattr("inspect")
            .unwrap()
            .call1((&frozen,))
            .unwrap();
        assert_eq!(
            seen.get_item("last_step")
                .unwrap()
                .extract::<u64>()
                .unwrap(),
            20,
            "the largest step, even though step 10 was reported last"
        );
        let values: Vec<(u64, Vec<f64>)> = seen.get_item("values").unwrap().extract().unwrap();
        assert_eq!(
            values,
            vec![(20, vec![0.5, 0.5]), (10, vec![0.7, 0.3])],
            "every component survives — dropping all but one would have kept the annotation \
             shorter and the data wrong — and a repeated step keeps its last value"
        );
        let list_form: Vec<(u64, Vec<f64>)> =
            seen.get_item("list_form").unwrap().extract().unwrap();
        assert_eq!(
            list_form,
            vec![
                (20, vec![0.4, 0.6]),
                (10, vec![0.7, 0.3]),
                (20, vec![0.5, 0.5])
            ],
            "and the list still holds both reports of step 20, which is why it stays beside the \
             dict rather than being replaced by it"
        );
    });
}

/// 39. `distributions` has the documented per-kind shape.
///
/// atune's own shape, not Optuna's `BaseDistribution` objects, so the docstring is
/// the specification and this is what holds it to it — including the `choices`
/// entries carrying the types `params` gives them.
#[test]
fn distributions_describe_each_kind_with_its_bounds_or_choices() {
    crate::init_python();
    Python::attach(|py| {
        let frozen = Bound::new(py, crate::frozen::FrozenTrial::new(fabricated_trial())).unwrap();
        let dists = frozen.getattr("distributions").unwrap();
        let entry = |name: &str| dists.get_item(name).unwrap();
        let kind = |name: &str| {
            entry(name)
                .get_item("kind")
                .unwrap()
                .extract::<String>()
                .unwrap()
        };

        assert_eq!(kind("lr"), "float");
        let float = entry("lr");
        assert_eq!(
            float.get_item("low").unwrap().extract::<f64>().unwrap(),
            1e-5
        );
        assert_eq!(
            float.get_item("high").unwrap().extract::<f64>().unwrap(),
            1e-1
        );
        assert!(float.get_item("log").unwrap().extract::<bool>().unwrap());
        assert!(
            float.get_item("step").unwrap().is_none(),
            "a continuous float has no step, and says so with None rather than 0.0"
        );

        assert_eq!(kind("n"), "int");
        let int = entry("n");
        assert_eq!(int.get_item("low").unwrap().extract::<i64>().unwrap(), 2);
        assert_eq!(int.get_item("step").unwrap().extract::<i64>().unwrap(), 2);

        assert_eq!(kind("opt"), "categorical");
        assert_eq!(
            entry("opt")
                .get_item("choices")
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap(),
            vec!["adam".to_owned(), "sgd".to_owned()],
            "the choices carry the types `params` gives them, through the same helper"
        );

        assert_eq!(kind("amp"), "bool");
        assert_eq!(
            entry("amp").len().unwrap(),
            1,
            "a bool carries nothing but its kind"
        );
    });
}

/// 40. The same fields on a **real** run: populated for a
///     finished trial, and `intermediate_values` is the dict Python's own
///     `dict(trial.intermediates)` builds.
#[test]
fn a_finished_trial_from_a_real_run_carries_its_times_and_reports() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"frozen_real",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    for step in range(3):
        trial.report(x + step, step)
    return x

study.optimize(objective, n_trials=3)

done = study.trials[0]
started = done.datetime_start is not None
finished = done.datetime_complete is not None
ordered = done.datetime_start <= done.datetime_complete
consistent = done.duration == done.datetime_complete - done.datetime_start
non_negative = done.duration.total_seconds() >= 0.0
last_step = done.last_step
dict_form = list(done.intermediate_values.items())
list_form = done.intermediates
agree = done.intermediate_values == dict(list_form)
dist_kinds = sorted((name, dist["kind"]) for name, dist in done.distributions.items())
"#,
        );
        let flag = |name: &str| module.getattr(name).unwrap().extract::<bool>().unwrap();
        assert!(
            flag("started") && flag("finished"),
            "a completed trial has both timestamps"
        );
        assert!(flag("ordered"), "it finished no earlier than it started");
        assert!(
            flag("consistent"),
            "duration must equal complete - start, not merely be non-None"
        );
        assert!(flag("non_negative"), "and it must not be negative");
        assert_eq!(
            module
                .getattr("last_step")
                .unwrap()
                .extract::<u64>()
                .unwrap(),
            2,
            "three reports, at steps 0, 1 and 2"
        );
        let dict_form: Vec<(u64, f64)> = module.getattr("dict_form").unwrap().extract().unwrap();
        let list_form: Vec<(u64, f64)> = module.getattr("list_form").unwrap().extract().unwrap();
        assert_eq!(
            dict_form, list_form,
            "on a single-objective trial the dict is the list, keyed by step"
        );
        assert!(
            flag("agree"),
            "and `dict(trial.intermediates)` must build the very same dict"
        );
        let dist_kinds: Vec<(String, String)> =
            module.getattr("dist_kinds").unwrap().extract().unwrap();
        assert_eq!(
            dist_kinds,
            vec![("x".to_owned(), "float".to_owned())],
            "the distributions hold exactly the parameters the trial suggested"
        );
    });
}

/// 41. The `None` cases: a `running` trial has no completion and no
///     duration, and a pre-start failed reservation has no start or duration.
///
/// These are what an "expose the millis and be done" implementation gets wrong.
/// Core stamps `created_at_millis` on **every** record, including one no worker
/// has claimed, so handing that field back as `datetime_start` would give a
/// never-started trial a start time — and Optuna answers `None` there.
#[test]
fn an_unfinished_trial_and_a_pre_start_failure_expose_exact_times() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"frozen_none",
            cr#"
import atune

# A `running` trial: asked for, never told.
running = atune.create_study(direction="minimize", seed=0)
handle = running.ask()
handle.suggest_float("x", 0.0, 1.0)
live = running.trials[-1]
live_state = live.state
live_started = live.datetime_start is not None
live_complete = live.datetime_complete
live_duration = live.duration
live_last_step = live.last_step

# A pre-start `failed` trial: the grid runs out, and the durable reservation
# that discovered it is terminalized without ever being claimed.
grid = atune.samplers.Grid(search_space={"opt": ["a", "b"]})
exhausted = atune.create_study(direction="minimize", sampler=grid, seed=0)
def cat_objective(trial):
    return 1.0 if trial.suggest_categorical("opt", ["a", "b"]) == "a" else 0.0
exhausted.optimize(cat_objective, n_trials=4)
idle = [t for t in exhausted.trials if t.state == "failed"]
n_idle = len(idle)
idle_start = idle[0].datetime_start if idle else "missing"
idle_complete = idle[0].datetime_complete if idle else "missing"
idle_duration = idle[0].duration if idle else "missing"
"#,
        );
        assert_eq!(
            module
                .getattr("live_state")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "running"
        );
        assert!(
            module
                .getattr("live_started")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "a running trial has started, so it has a start time"
        );
        assert!(
            module.getattr("live_complete").unwrap().is_none()
                && module.getattr("live_duration").unwrap().is_none(),
            "but it has not finished, so it has neither a completion nor a duration"
        );
        assert!(
            module.getattr("live_last_step").unwrap().is_none(),
            "and nothing was reported, so there is no last step"
        );
        assert_eq!(
            module
                .getattr("n_idle")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1,
            "grid exhaustion leaves exactly one diagnosable pre-start failure"
        );
        assert!(
            module.getattr("idle_start").unwrap().is_none()
                && !module.getattr("idle_complete").unwrap().is_none()
                && module.getattr("idle_duration").unwrap().is_none(),
            "a pre-start failure has no start or duration, but does have its terminal time; the \
             record's creation time is never dressed up as a start"
        );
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

/// 44. `n_trials=None` with a `timeout=` ends on the **deadline**,
///     and every trial it recorded is a whole trial.
///
/// Deliberately not a wall-clock assertion. The first run has *no* trial bound
/// and a sampler that never exhausts, so the only thing that can end it is the
/// timeout — if the deadline were not honoured the test would hang rather than
/// fail on a tight window. The second run pins the other direction: a
/// thousand-trial bound that the timeout cuts short, so `n < 1000` proves the
/// deadline (not the count) ended it. The invariants — every state `complete`,
/// nothing left `running` or `waiting`, at least one trial — are what "no trial
/// is half-recorded" means here.
#[test]
fn timeout_ends_the_run_and_records_whole_trials() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"timeout_stops",
            cr#"
import atune, time

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    time.sleep(0.05)
    return x

# No trial bound at all: the timeout is the only stop condition there is.
unbounded = atune.create_study(direction="minimize", seed=0)
unbounded.optimize(objective, n_trials=None, timeout=0.3)
unbounded_states = [t.state for t in unbounded.trials]
unbounded_values = [t.value for t in unbounded.trials]

# A bound the timeout must cut short: 1000 trials of 50 ms cannot fit in 0.3 s.
bounded = atune.create_study(direction="minimize", seed=0)
bounded.optimize(objective, n_trials=1000, timeout=0.3)
bounded_n = len(bounded.trials)
bounded_states = [t.state for t in bounded.trials]

# A timeout that cannot be meant is refused rather than read as "stop now".
try:
    atune.create_study(seed=0).optimize(objective, n_trials=1, timeout=-1.0)
    refused = "accepted"
except atune.AtuneError as error:
    refused = str(error)
"#,
        );
        let states = |name: &str| {
            module
                .getattr(name)
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap()
        };
        let unbounded_states = states("unbounded_states");
        assert!(
            !unbounded_states.is_empty(),
            "the timeout must let at least one trial run"
        );
        assert!(
            unbounded_states.iter().all(|state| state == "complete"),
            "every recorded trial must be whole, got {unbounded_states:?}"
        );
        let values: Vec<Option<f64>> = module
            .getattr("unbounded_values")
            .unwrap()
            .extract()
            .unwrap();
        assert!(
            values.iter().all(Option::is_some),
            "a complete trial carries its value: {values:?}"
        );
        let bounded_n: usize = module.getattr("bounded_n").unwrap().extract().unwrap();
        assert!(
            (1..1000).contains(&bounded_n),
            "the deadline, not the trial count, must have ended the run; ran {bounded_n} trials"
        );
        assert!(
            states("bounded_states")
                .iter()
                .all(|state| state == "complete"),
            "no trial may be left half-recorded when the deadline bites"
        );
        let refused: String = module.getattr("refused").unwrap().extract().unwrap();
        assert!(
            refused.contains("timeout="),
            "a negative timeout must be refused, naming the keyword; got {refused:?}"
        );
    });
}

/// 45. `Study.stop()` from inside an objective ends the run after
///     the trial that called it — and that trial is recorded like any other.
#[test]
fn stop_from_an_objective_ends_the_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"stop_objective",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
calls = {"n": 0}
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    calls["n"] += 1
    if calls["n"] == 3:
        study.stop()
    return x
# A bound far beyond what should run, so only the stop can end this.
study.optimize(objective, n_trials=50)
n_calls = calls["n"]
states = [t.state for t in study.trials]
last_has_value = study.trials[-1].value is not None
"#,
        );
        let n_calls: usize = module.getattr("n_calls").unwrap().extract().unwrap();
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            n_calls, 3,
            "the objective must not be called again after stop"
        );
        assert_eq!(
            states,
            vec!["complete".to_owned(); 3],
            "the trial that asked to stop is completed and recorded, like any other"
        );
        assert!(
            module
                .getattr("last_has_value")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "stop() is not a cancellation: the trial in flight keeps its value"
        );
    });
}

/// 46. `Study.stop()` from inside a **callback** ends the run, with
///     `n_trials=None` — the two features that only compose if the callback runs
///     before the next `ask`.
#[test]
fn stop_from_a_callback_ends_the_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"stop_callback",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)
seen = []
def watchdog(_study, trial):
    seen.append(trial.number)
    if len(seen) == 2:
        _study.stop()
study.optimize(objective, n_trials=None, callbacks=[watchdog])
seen_numbers = seen
n_trials = len(study.trials)
"#,
        );
        let seen: Vec<usize> = module.getattr("seen_numbers").unwrap().extract().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(
            seen,
            vec![0, 1],
            "the callback saw exactly the trials that ran"
        );
        assert_eq!(
            n_trials, 2,
            "an unbounded run must end on the callback's stop()"
        );
    });
}

/// 47. A callback is called once per trial, in order, with
///     Optuna's two arguments: the very `Study` object and the finished
///     `FrozenTrial`.
///
/// This BITES on the arguments: passing anything but `(study, frozen_trial)` —
/// a trial alone, a copy of the study — breaks every migrated Optuna callback,
/// and the `is` check is what pins the identity rather than the shape.
#[test]
fn callbacks_receive_the_study_and_the_finished_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"callback_args",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    if trial.number == 2:
        raise atune.Pruned()
    if trial.number == 3:
        raise ValueError("boom")
    return x
first = []
second = []
def one(arg_study, trial):
    first.append((arg_study is study, trial.number, trial.state, trial.value is not None))
def two(arg_study, trial):
    second.append(trial.number)
raised = ""
try:
    study.optimize(objective, n_trials=5, callbacks=[one, two])
except ValueError as error:
    raised = str(error)
numbers = [entry[1] for entry in first]
identical = all(entry[0] for entry in first)
states = [entry[2] for entry in first]
order = second
seen_len = len(study.trials)
"#,
        );
        let numbers: Vec<usize> = module.getattr("numbers").unwrap().extract().unwrap();
        assert_eq!(
            numbers,
            vec![0, 1, 2, 3, 4],
            "once per trial, in trial order — including the pruned and the failed one"
        );
        assert!(
            module
                .getattr("identical")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "the first argument must be the study object itself, as Optuna's is"
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            states,
            vec![
                "complete".to_owned(),
                "complete".to_owned(),
                "pruned".to_owned(),
                "failed".to_owned(),
                "complete".to_owned(),
            ],
            "the trial is already recorded when the callback sees it"
        );
        let order: Vec<usize> = module.getattr("order").unwrap().extract().unwrap();
        assert_eq!(
            order,
            vec![0, 1, 2, 3, 4],
            "every callback runs for every trial"
        );
        assert_eq!(
            module
                .getattr("seen_len")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            5
        );
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        assert!(
            raised.contains("boom"),
            "the objective's exception still re-raises after the run: {raised:?}"
        );
    });
}

/// 48. An exception raised **by a callback** is treated exactly as
///     one raised by an objective: the run finishes, the trials are unaffected,
///     and the first exception re-raises verbatim afterwards.
#[test]
fn a_callback_exception_re_raises_after_the_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"callback_raises",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)
calls = {"n": 0}
def bad(_study, _trial):
    calls["n"] += 1
    raise ValueError("callback boom %d" % calls["n"])
def after(_study, _trial):
    calls["after"] = calls.get("after", 0) + 1
raised = ""
kind = ""
try:
    study.optimize(objective, n_trials=4, callbacks=[bad, after])
except BaseException as error:
    raised = str(error)
    kind = type(error).__name__
states = [t.state for t in study.trials]
n_calls = calls["n"]
n_after = calls.get("after", 0)
"#,
        );
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        assert_eq!(
            kind, "ValueError",
            "the exception re-raises with its own type"
        );
        assert_eq!(
            raised, "callback boom 1",
            "the FIRST exception wins, verbatim"
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            states,
            vec!["complete".to_owned(); 4],
            "a raising callback neither stops the run nor changes what a trial recorded"
        );
        assert_eq!(
            module
                .getattr("n_calls")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            4,
            "the callback keeps being called: the run continues"
        );
        assert_eq!(
            module
                .getattr("n_after")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            0,
            "the callbacks after the raising one are skipped for that trial"
        );
    });
}

/// 49. `catch=` is the one thing that changes behaviour: an
///     exception of a caught type is **not** re-raised at the end of the run,
///     while one that is not in `catch` still is. Either way every trial is
///     recorded `failed` and the run completes — atune's contract, unchanged.
#[test]
fn catch_swallows_only_the_types_it_names() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"catch_types",
            cr#"
import atune

class Flaky(RuntimeError):
    pass

def objective(trial):
    trial.suggest_float("x", 0.0, 1.0)
    raise Flaky("bad configuration")

# The exact type.
caught = atune.create_study(seed=0)
caught_outcome = "returned"
try:
    caught.optimize(objective, n_trials=4, catch=(Flaky,))
except BaseException as error:
    caught_outcome = "raised:" + type(error).__name__
caught_states = [t.state for t in caught.trials]

# A base class of it: `catch` is subclass-aware, as Optuna's `except` is.
by_base = atune.create_study(seed=0)
by_base_outcome = "returned"
try:
    by_base.optimize(objective, n_trials=2, catch=(RuntimeError,))
except BaseException as error:
    by_base_outcome = "raised:" + type(error).__name__

# Not in `catch`: today's behaviour, unchanged.
uncaught = atune.create_study(seed=0)
uncaught_outcome = "returned"
try:
    uncaught.optimize(objective, n_trials=3, catch=(KeyError,))
except BaseException as error:
    uncaught_outcome = "raised:" + type(error).__name__
uncaught_states = [t.state for t in uncaught.trials]
"#,
        );
        let text = |name: &str| module.getattr(name).unwrap().extract::<String>().unwrap();
        let states = |name: &str| {
            module
                .getattr(name)
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap()
        };
        assert_eq!(
            text("caught_outcome"),
            "returned",
            "a caught exception must not be re-raised when the run ends"
        );
        assert_eq!(
            states("caught_states"),
            vec!["failed".to_owned(); 4],
            "swallowing the exception does not hide the failures: every trial is recorded failed"
        );
        assert_eq!(
            text("by_base_outcome"),
            "returned",
            "catch=(RuntimeError,) swallows a RuntimeError subclass"
        );
        assert_eq!(
            text("uncaught_outcome"),
            "raised:Flaky",
            "an exception not in catch= re-raises verbatim, as before"
        );
        assert_eq!(
            states("uncaught_states"),
            vec!["failed".to_owned(); 3],
            "and the run still completed all its trials first"
        );
    });
}

/// 50. The arguments are validated rather than quietly ignored: a
///     `catch` element that is not an exception type raises, and so does a
///     `callbacks` element that is not callable (a keyword that is
///     accepted and does nothing makes the script mean something else).
#[test]
fn catch_and_callbacks_validate_their_elements() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"catch_validation",
            cr#"
import atune
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)

def outcome(**kwargs):
    study = atune.create_study(seed=0)
    try:
        study.optimize(objective, n_trials=1, **kwargs)
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted:" + str(len(study.trials))

not_a_type = outcome(catch=(ValueError, 3))
not_an_exception = outcome(catch=(int,))
a_string = outcome(catch="ValueError")
not_callable = outcome(callbacks=[42])
# The empty default, and an explicit empty tuple, both mean "catch nothing".
empty = outcome(catch=())
"#,
        );
        let text = |name: &str| module.getattr(name).unwrap().extract::<String>().unwrap();
        for name in ["not_a_type", "not_an_exception", "a_string"] {
            let outcome = text(name);
            assert!(
                outcome.starts_with("atune-error:") && outcome.contains("exception"),
                "{name} must raise, naming what catch= takes; got {outcome:?}"
            );
        }
        let not_callable = text("not_callable");
        assert!(
            not_callable.starts_with("atune-error:") && not_callable.contains("callable"),
            "a non-callable callback must raise; got {not_callable:?}"
        );
        assert_eq!(
            text("empty"),
            "accepted:1",
            "catch=() is Optuna's default and catches nothing"
        );
    });
}

/// 51. `stop()` outside a run is harmless — the next `optimize`
///     clears the flag — and `callbacks` with `n_jobs > 1` is refused loudly
///     rather than failing inside the callback on a worker thread.
///
/// The first half BITES: without the reset, a stray `stop()` (or one left over
/// from the previous run) would make the next `optimize` return after zero
/// trials, which reads exactly like a study whose budget was already spent.
#[test]
fn stop_outside_a_run_is_harmless_and_callbacks_need_one_worker() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"stop_outside",
            cr#"
import atune
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)

study = atune.create_study(direction="minimize", seed=0)
study.stop()                      # nothing is running: a no-op
before = len(study.trials)
study.optimize(objective, n_trials=3)
after_stray_stop = len(study.trials)

# And a stop that ended a run does not bleed into the next one.
def stopping(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    study.stop()
    return x
study.optimize(stopping, n_trials=10)
after_stop_run = len(study.trials)
study.optimize(objective, n_trials=2)
after_next_run = len(study.trials)

parallel = atune.create_study(seed=0)
try:
    parallel.optimize(objective, n_trials=4, n_jobs=2, callbacks=[lambda s, t: None])
    refusal = "accepted"
except atune.AtuneError as error:
    refusal = str(error)
"#,
        );
        let count = |name: &str| module.getattr(name).unwrap().extract::<usize>().unwrap();
        assert_eq!(count("before"), 0);
        assert_eq!(
            count("after_stray_stop"),
            3,
            "a stop() with no run in flight must not end the next one"
        );
        assert_eq!(
            count("after_stop_run"),
            4,
            "the stopping run contributed exactly its one trial"
        );
        assert_eq!(
            count("after_next_run"),
            6,
            "the previous run's stop must not bleed into this one"
        );
        let refusal: String = module.getattr("refusal").unwrap().extract().unwrap();
        assert!(
            refusal.contains("n_jobs=1"),
            "callbacks with n_jobs > 1 must be refused, saying what to do; got {refusal:?}"
        );
    });
}

/// User attributes cross the binding as JSON-shaped Python values and survive
/// the ask/tell terminal transition.
#[test]
fn user_attrs_round_trip() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"user_attrs",
            cr#"
import atune

study = atune.create_study(direction="minimize")
study.set_user_attr("dataset", {"sha": "abc", "folds": [1, None, True]})
study.set_user_attr("threshold", 0.25)
study_attrs = study.user_attrs
study_round_trip = study_attrs == {"dataset": {"sha": "abc", "folds": [1, None, True]},
                                  "threshold": 0.25}

trial = study.ask()
trial.set_user_attr("metrics", {"losses": (1, 2), "ok": True})
trial_attrs = trial.user_attrs
trial_round_trip = trial_attrs == {"metrics": {"losses": [1, 2], "ok": True}}
study.tell(trial, 1.0)
frozen_attrs = study.trials[0].user_attrs
frozen_round_trip = frozen_attrs == {"metrics": {"losses": [1, 2], "ok": True}}
"#,
        );
        let study_attrs: String = module
            .getattr("study_attrs")
            .unwrap()
            .repr()
            .unwrap()
            .extract()
            .unwrap();
        let trial_attrs: String = module
            .getattr("trial_attrs")
            .unwrap()
            .repr()
            .unwrap()
            .extract()
            .unwrap();
        let frozen_attrs: String = module
            .getattr("frozen_attrs")
            .unwrap()
            .repr()
            .unwrap()
            .extract()
            .unwrap();
        assert!(
            module
                .getattr("study_round_trip")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            module
                .getattr("trial_round_trip")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            module
                .getattr("frozen_round_trip")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            study_attrs.contains("abc"),
            "study attrs were {study_attrs:?}"
        );
        assert!(
            study_attrs.contains("folds"),
            "study attrs were {study_attrs:?}"
        );
        assert!(
            trial_attrs.contains("losses"),
            "trial attrs were {trial_attrs:?}"
        );
        assert!(
            frozen_attrs.contains("losses"),
            "frozen attrs were {frozen_attrs:?}"
        );
    });
}

/// Study and trial user attributes reject the reserved `atune:` namespace.
#[test]
fn reserved_user_attrs_are_rejected() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"reserved_user_attrs",
            cr#"
import atune

study = atune.create_study(direction="minimize")
study_reserved = ""
try:
    study.set_user_attr("atune:generated", 1)
except atune.AtuneError as error:
    study_reserved = str(error)

trial_reserved = ""
trial = study.ask()
try:
    trial.set_user_attr("atune:generated", 1)
except atune.AtuneError as error:
    trial_reserved = str(error)
study.tell(trial, 2.0)
"#,
        );
        let study_reserved: String = module.getattr("study_reserved").unwrap().extract().unwrap();
        let trial_reserved: String = module.getattr("trial_reserved").unwrap().extract().unwrap();
        assert!(
            study_reserved.contains("atune:"),
            "error was {study_reserved:?}"
        );
        assert!(
            trial_reserved.contains("atune:"),
            "error was {trial_reserved:?}"
        );
    });
}

/// Objective-created trial attrs use the live `TrialCtx` path and are visible
/// from the immutable trial snapshot after the objective returns.
#[test]
fn objective_trial_attrs_round_trip() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"objective_user_attrs",
            cr#"
import atune

study = atune.create_study(direction="minimize")
def objective(trial):
    trial.set_user_attr("model", {"layers": [32, 16], "activation": "relu"})
    return 0.5

study.optimize(objective, n_trials=1)
objective_attrs = study.trials[0].user_attrs
"#,
        );
        let attrs: String = module
            .getattr("objective_attrs")
            .unwrap()
            .repr()
            .unwrap()
            .extract()
            .unwrap();
        assert!(attrs.contains("layers"), "objective attrs were {attrs:?}");
        assert!(attrs.contains("relu"), "objective attrs were {attrs:?}");
    });
}

/// 52. `FrozenTrial` is a **value**: two reads of one trial compare equal, hash
///     alike, and work as a `dict` key or in a `set`; a trial that has changed
///     state does not.
///
/// It BITES on the identity comparison this replaced. Every read builds fresh
/// wrappers, so `study.trials[0] == study.trials[0]` was `False` — `best in
/// study.trials` was always `False` too, and a `set` of trials deduplicated
/// nothing. It also BITES the other way: hashing a field that changes as a trial
/// finishes would lose the key in the dict it was put in, so the hash is taken
/// over the identity a value-equal pair always shares.
#[test]
fn a_frozen_trial_is_a_value_not_an_identity() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"frozen_equality",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)
study.optimize(objective, n_trials=3)

first, again = study.trials[0], study.trials[0]
same = first == again
same_hash = hash(first) == hash(again)
distinct = study.trials[0] != study.trials[1]
best_is_in = study.best_trial in study.trials
deduplicated = len({trial for trial in study.trials} | {trial for trial in study.trials})
keyed = {trial: trial.number for trial in study.trials}[study.trials[2]]
not_a_trial = study.trials[0] == "not a trial"

# One `tp_richcompare` slot backs all six comparisons, so `__lt__` and friends
# exist — and refuse, as `object`'s do. A trial is a value, not an order.
try:
    study.trials[0] < study.trials[1]
    ordered = "accepted"
except TypeError as error:
    ordered = str(error)

# A snapshot is of a moment: the same trial in flight and finished differ.
live = atune.create_study(direction="minimize", seed=0)
trial = live.ask()
mid_flight = live.trials[0]
live.tell(trial, 0.5)
finished = live.trials[0]
changed = mid_flight != finished
"#,
        );
        let flag = |name: &str| module.getattr(name).unwrap().extract::<bool>().unwrap();
        assert!(flag("same"), "two reads of one trial must compare equal");
        assert!(flag("same_hash"), "equal trials must hash alike");
        assert!(
            flag("distinct"),
            "two different trials must not compare equal"
        );
        assert!(flag("best_is_in"), "`best_trial in study.trials` must hold");
        assert!(
            flag("changed"),
            "a snapshot taken in flight must not equal the finished record"
        );
        assert!(
            !flag("not_a_trial"),
            "comparing against a non-trial must be False, not an error"
        );
        assert_eq!(
            module
                .getattr("deduplicated")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            3,
            "a set of two reads of the same three trials must hold three"
        );
        assert_eq!(
            module.getattr("keyed").unwrap().extract::<u64>().unwrap(),
            2,
            "a trial must work as a dict key"
        );
        let ordered: String = module.getattr("ordered").unwrap().extract().unwrap();
        assert!(
            ordered.contains("not supported"),
            "`<` on two trials must refuse rather than invent an order; got {ordered:?}"
        );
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

/// `target_value` ends `optimize` once the best trial meets it, and `ask`
/// then refuses a new trial.
#[test]
fn target_value_stops_a_python_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"target_value",
            cr#"
import atune
study = atune.create_study(target_value=0.3)
study.optimize(lambda trial: 1.0 / (trial.number + 1), n_trials=100)
n_trials = len(study.trials)
try:
    study.ask()
    asked = "accepted"
except atune.AtuneError as error:
    asked = str(error)
refusals = []
for kwargs in ({"direction": ["minimize", "maximize"]}, {}):
    try:
        atune.create_study(target_value=float("nan") if not kwargs else 1.0, **kwargs)
        refusals.append("accepted")
    except atune.AtuneError as error:
        refusals.append(str(error))
"#,
        );
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_trials, 4, "1.0, 0.5, 0.33 then 0.25 meets the target");
        let asked: String = module.getattr("asked").unwrap().extract().unwrap();
        assert!(asked.contains("target value"), "{asked}");
        let refusals: Vec<String> = module.getattr("refusals").unwrap().extract().unwrap();
        assert!(refusals[0].contains("single-objective"), "{refusals:?}");
        assert!(refusals[1].contains("finite"), "{refusals:?}");
    });
}

/// `Pbt` accepts a horizon and a tie policy and rejects invalid values.
#[test]
fn pbt_accepts_a_horizon_and_a_tie_policy() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
            py,
            c"pbt_knobs",
            cr#"
import atune
atune.schedulers.Pbt(10, horizon=100, tie_break="seeded")
errors = []
for kwargs in ({"horizon": 0}, {"tie_break": "random"}):
    try:
        atune.schedulers.Pbt(10, **kwargs)
        errors.append("accepted")
    except atune.AtuneError as error:
        errors.append(str(error))
"#,
        );
        let errors: Vec<String> = module.getattr("errors").unwrap().extract().unwrap();
        assert!(errors[0].contains("horizon"), "{errors:?}");
        assert!(errors[1].contains("tie_break"), "{errors:?}");
    });
}

#[test]
fn population_bindings_validate_construction_and_restore() {
    crate::init_python();
    Python::attach(|py| {
        run(
            py,
            c"population_validation",
            cr"
import atune
import atune.pb2
import json
space = {'x': {'kind': 'float', 'low': 0.01, 'high': 1.0, 'log': True},
         'k': {'kind': 'int', 'low': 2, 'high': 8, 'step': 2}}
def invalid(call, text):
    try:
        call()
    except atune.AtuneError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError('expected AtuneError')
invalid(lambda: atune.pb2.InRunPopulation(space, 1), 'members')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, explore='typo'), 'explore=')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, direction='typo'), 'direction')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, quantile=0), 'quantile')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, trust_region=0), 'trust_region')
invalid(lambda: atune.pb2.InRunPopulation({}, 4), 'axes')
invalid(lambda: atune.pb2.InRunPopulation({'b': {'kind': 'bool'}}, 4), 'Float or Int')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, initial={4: {'x': 0.2, 'k': 4}}), 'member')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, initial={0: {'x': 0.2}}), 'initial')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, initial={0: {'x': 2, 'k': 4}}), 'outside')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, initial={0: {'z': 0}}), 'unknown parameter')
invalid(lambda: atune.pb2.Ipbt(space, 0, 10, 1), 'members')
invalid(lambda: atune.pb2.Ipbt(space, 4, 0, 1), 'budget')
invalid(lambda: atune.pb2.Ipbt(space, 4, 10, 11), 'step')
invalid(lambda: atune.pb2.Ipbt(space, 4, 10, 1, oversample=0), 'oversample')
invalid(lambda: atune.pb2.Ipbt(space, 4, 10, 1, patience=0), 'patience')
invalid(lambda: atune.pb2.Ipbt({'b': {'kind': 'bool'}}, 4, 10, 1), 'Float or Int')
p = atune.pb2.InRunPopulation(space, 4, initial={0: {'x': 0.2, 'k': 4}})
assert p.params(0) == {'x': 0.2, 'k': 4}
assert p.members == 4 and p.observations == 0 and p.best() is None
assert p.lineage(0) == [{'progress': 0.0, 'params': p.params(0)}]
q = atune.pb2.Ipbt(space, 4, 10, 1)
assert q.members == 4 and q.slots == 8 and q.restarts == 0 and q.clock == 0
assert q.best() is None
invalid(q.decide, 'every active slot')
invalid(lambda: p.params(4), 'member')
invalid(lambda: p.lineage(4), 'member')
invalid(lambda: p.report(4, 0, 1), 'member')
invalid(lambda: p.report(0, float('nan'), 1), 'progress')
p.report(0, 2, 1)
invalid(lambda: p.report(0, 1, 1), 'progress')
invalid(lambda: q.params(8), 'slot')
invalid(lambda: q.report(8, 1), 'slot')
for controller, foreign in [(p, q), (q, p)]:
    before = controller.snapshot()
    assert isinstance(before, bytes)
    invalid(lambda: controller.restore(b'bad'), 'invalid StateBlob')
    invalid(lambda: controller.restore(foreign.snapshot()), 'expected')
    blob = json.loads(before)
    blob['version'] += 1
    invalid(lambda: controller.restore(json.dumps(blob).encode()), 'expected')
    blob = json.loads(before)
    blob['data'] = {}
    invalid(lambda: controller.restore(json.dumps(blob).encode()), 'deserialization')
    assert controller.snapshot() == before
    controller.restore(before)
    assert controller.snapshot() == before
invalid(lambda: atune.pb2.InRunPopulation(space, 4, seed=1).restore(p.snapshot()), 'seed')
invalid(lambda: atune.pb2.Ipbt(space, 4, 11, 1).restore(q.snapshot()), 'configuration')
# Every exposed builder option also accepts an explicit nondefault value.
atune.pb2.InRunPopulation(space, 4, direction='minimize', explore='perturb',
    quantile=0.5, ready_reports=1, resample_probability=0, candidates=8,
    start_fitness_input=False, max_observations=16, trust_region=None, seed=9)
atune.pb2.Ipbt(space, 4, 20, 2, direction='minimize', oversample=1,
    quantile=0.5, patience=2, slow_window=3, shrink=0.3, perturb=0.2,
    random_params_on_restart=0.25, random_weights_on_restart=0.25,
    step_multiplier=1.5, history=16, candidates=4, seed=9)
",
        );
    });
}

/// Assert Python scalars keep the Rust assignment's exact float bits/int values.
fn assert_population_params(params: &Bound<'_, PyAny>, expected: &atune_facade::space::Assignment) {
    use atune_facade::space::ParamValue;
    assert_eq!(params.len().unwrap(), expected.len());
    for (name, value) in expected {
        let actual = params.get_item(name).unwrap();
        match value {
            ParamValue::F64(value) => {
                assert_eq!(actual.extract::<f64>().unwrap().to_bits(), value.to_bits());
            }
            ParamValue::I64(value) => assert_eq!(actual.extract::<i64>().unwrap(), *value),
            _ => panic!("numeric test space expected"),
        }
    }
}

fn population_test_space() -> atune_facade::space::SpaceSchema {
    use atune_facade::space::{Distribution, ParamSpec, SpaceSchema};
    SpaceSchema::new(vec![
        ParamSpec::new("x", Distribution::new_float(0.01, 1.0, true, None).unwrap()).unwrap(),
        ParamSpec::new("k", Distribution::new_int(2, 8, false, 2).unwrap()).unwrap(),
    ])
    .unwrap()
}

const INRUN_PYTHON_LOOP: &std::ffi::CStr = cr"
import atune
import atune.pb2
space = {'x': {'kind': 'float', 'low': 0.01, 'high': 1.0, 'log': True},
         'k': {'kind': 'int', 'low': 2, 'high': 8, 'step': 2}}
traces = {}
for explore in ['pb2', 'perturb']:
    def new():
        return atune.pb2.InRunPopulation(space, 4, explore=explore, candidates=8, seed=19)
    p, resumed = new(), new()
    weights = [1.0, 2.0, 3.0, 4.0]
    trace = []
    exploit_count = 0
    for boundary in range(6):
        for member in range(4):
            p.report(member, boundary, member + boundary * 0.1, member != 0 or boundary != 3)
            resumed.report(member, boundary, member + boundary * 0.1, member != 0 or boundary != 3)
            if member == 1:
                # A snapshot includes staged reports, not just completed rounds.
                resumed = new()
                resumed.restore(p.snapshot())
        assert p.best() == 3
        actions = p.decide()
        assert actions == resumed.decide()
        for action in actions:
            assert action['recipient'] != action['donor']
            weights[action['recipient']] = weights[action['donor']]
            assert p.params(action['recipient']) == action['params']
            assert p.lineage(action['recipient'])[-1]['params'] == action['params']
        exploit_count += len(actions)
        params = [p.params(i) for i in range(4)]
        for i, values in enumerate(params):
            assert 0.01 <= values['x'] <= 1.0
            assert values['k'] in [2, 4, 6, 8] and type(values['k']) is int
            assert values == resumed.params(i)
            assert p.lineage(i) == resumed.lineage(i)
        assert p.snapshot() == resumed.snapshot()
        trace.append((actions, params, p.snapshot()))
    assert exploit_count > 0 and p.observations > 0
    traces[explore] = trace
";

#[test]
fn inrun_python_loop_matches_rust_and_snapshot_continuation() {
    use atune_facade::pb2::{Explore, InRunPopulation};
    crate::init_python();
    Python::attach(|py| {
        let module = run(py, c"inrun_python_parity", INRUN_PYTHON_LOOP);
        for (label, explore) in [("pb2", Explore::Pb2), ("perturb", Explore::Perturb)] {
            let mut rust = InRunPopulation::builder(population_test_space(), 4)
                .explore(explore)
                .candidates(8)
                .seed(19)
                .build()
                .unwrap();
            let trace = module.getattr("traces").unwrap().get_item(label).unwrap();
            for boundary in 0..6_u32 {
                for member in 0..4 {
                    rust.report(
                        member,
                        f64::from(boundary),
                        f64::from(u32::try_from(member).unwrap()) + f64::from(boundary) * 0.1,
                        member != 0 || boundary != 3,
                    )
                    .unwrap();
                }
                let actions = rust.decide().unwrap();
                let row = trace.get_item(boundary).unwrap();
                let actual_actions = row.get_item(0).unwrap();
                assert_eq!(actual_actions.len().unwrap(), actions.len());
                for (index, action) in actions.iter().enumerate() {
                    let actual = actual_actions.get_item(index).unwrap();
                    assert_eq!(
                        actual
                            .get_item("recipient")
                            .unwrap()
                            .extract::<usize>()
                            .unwrap(),
                        action.recipient
                    );
                    assert_eq!(
                        actual
                            .get_item("donor")
                            .unwrap()
                            .extract::<usize>()
                            .unwrap(),
                        action.donor
                    );
                    assert_population_params(&actual.get_item("params").unwrap(), &action.params);
                }
                for member in 0..4 {
                    assert_population_params(
                        &row.get_item(1).unwrap().get_item(member).unwrap(),
                        rust.params(member).unwrap(),
                    );
                }
                assert_eq!(
                    row.get_item(2).unwrap().extract::<Vec<u8>>().unwrap(),
                    serde_json::to_vec(&rust.snapshot().unwrap()).unwrap()
                );
            }
        }
    });
}

const IPBT_PYTHON_LOOP: &std::ffi::CStr = cr"
import atune
import atune.pb2
space = {'x': {'kind': 'float', 'low': 0.01, 'high': 1.0, 'log': True},
         'k': {'kind': 'int', 'low': 2, 'high': 8, 'step': 2}}
def new():
    return atune.pb2.Ipbt(space, 4, 32.0, 1.0, patience=1, slow_window=2, seed=19)
p, resumed = new(), new()
active = set(range(p.slots))
weights = [float(i + 1) for i in range(p.slots)]
archives = {}
seen = set()
trace = []
while p.round() is not None:
    interval = p.round()
    assert interval == resumed.round()
    assert interval['slots'] == sorted(active)
    assert interval['step'] > 0
    for slot in interval['slots']:
        if interval['evaluate_start']:
            p.report_start(slot, float(slot))
            resumed.report_start(slot, float(slot))
        p.report(slot, float(slot))
        resumed.report(slot, float(slot))
        if slot == interval['slots'][0]:
            resumed = new()
            resumed.restore(p.snapshot())
    actions = p.decide()
    assert actions == resumed.decide()
    for action in actions:
        kind = action['kind']
        seen.add(kind)
        if kind == 'archive':
            assert action['slot'] in active
            archives[action['restart']] = weights[action['slot']]
        elif kind == 'copy':
            assert action['donor'] in active
            weights[action['recipient']] = weights[action['donor']]
            active.add(action['recipient'])
        elif kind == 'reinit':
            weights[action['slot']] = action['shrink'] * weights[action['slot']] + action['perturb'] * 100.0
            active.add(action['slot'])
        elif kind == 'retire':
            active.remove(action['slot'])
        else:
            raise AssertionError(kind)
    params = [p.params(i) for i in range(p.slots)]
    for i, values in enumerate(params):
        assert 0.01 <= values['x'] <= 1.0
        assert values['k'] in [2, 4, 6, 8] and type(values['k']) is int
        assert values == resumed.params(i)
    assert p.best() == resumed.best()
    assert p.clock == resumed.clock and p.restarts == resumed.restarts
    assert p.snapshot() == resumed.snapshot()
    trace.append((interval, actions, params, p.snapshot(), p.best()))
    assert len(trace) < 40
assert p.clock == 32.0 and p.restarts > 0
assert seen == {'copy', 'reinit', 'retire', 'archive'}
assert archives
if p.best()['kind'] == 'archived':
    assert p.best()['restart'] in archives
";

#[test]
fn ipbt_python_loop_applies_actions_matches_rust_and_restores() {
    use atune_facade::pb2::{Action, Ipbt};
    use serde_json::json;
    crate::init_python();
    Python::attach(|py| {
        let module = run(py, c"ipbt_python_parity", IPBT_PYTHON_LOOP);
        let mut rust = Ipbt::builder(population_test_space(), 4, 32.0, 1.0)
            .patience(1)
            .slow_window(2)
            .seed(19)
            .build()
            .unwrap();
        let trace = module.getattr("trace").unwrap();
        let mut index = 0;
        while let Some(interval) = rust.round() {
            let row = trace.get_item(index).unwrap();
            let actual_interval = crate::dto::json_from_py(&row.get_item(0).unwrap()).unwrap();
            assert_eq!(
                actual_interval,
                json!({"slots": interval.slots, "step": interval.step, "evaluate_start": interval.evaluate_start})
            );
            for slot in interval.slots {
                let fitness = f64::from(u32::try_from(slot).unwrap());
                if interval.evaluate_start {
                    rust.report_start(slot, fitness).unwrap();
                }
                rust.report(slot, fitness, true).unwrap();
            }
            let actions = rust.decide().unwrap();
            let expected: Vec<_> = actions.into_iter().map(|action| match action {
                Action::Copy { recipient, donor } => json!({"kind": "copy", "recipient": recipient, "donor": donor}),
                Action::Reinit { slot, shrink, perturb } => json!({"kind": "reinit", "slot": slot, "shrink": shrink, "perturb": perturb}),
                Action::Retire { slot } => json!({"kind": "retire", "slot": slot}),
                Action::Archive { slot, restart } => json!({"kind": "archive", "slot": slot, "restart": restart}),
            }).collect();
            assert_eq!(
                crate::dto::json_from_py(&row.get_item(1).unwrap()).unwrap(),
                json!(expected)
            );
            for slot in 0..rust.slots() {
                assert_population_params(
                    &row.get_item(2).unwrap().get_item(slot).unwrap(),
                    rust.params(slot).unwrap(),
                );
            }
            assert_eq!(
                row.get_item(3).unwrap().extract::<Vec<u8>>().unwrap(),
                serde_json::to_vec(&rust.snapshot().unwrap()).unwrap()
            );
            let expected_best = match rust.best().unwrap() {
                atune_facade::pb2::Best::Member { slot, fitness } => {
                    json!({"kind": "member", "slot": slot, "fitness": fitness})
                }
                atune_facade::pb2::Best::Archived { restart, fitness } => {
                    json!({"kind": "archived", "restart": restart, "fitness": fitness})
                }
            };
            assert_eq!(
                crate::dto::json_from_py(&row.get_item(4).unwrap()).unwrap(),
                expected_best
            );
            index += 1;
        }
        assert_eq!(index, trace.len().unwrap());
    });
}
