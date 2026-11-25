//! The extension module itself: submodule imports and stub registries.

use pyo3::prelude::{PyAnyMethods, Python};

use super::support;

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
        let module = support::run(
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

/// The top-level `atune.__all__`, sorted.
const TOP_LEVEL_NAMES: [&str; 29] = [
    "AtuneError",
    "FrozenTrial",
    "LedgerEntry",
    "LineageNode",
    "Mabc",
    "MaxTrialsCallback",
    "OnlineTuner",
    "OptunaImportReport",
    "OutcomeUncertainError",
    "Paused",
    "PbtLite",
    "Pruned",
    "ReevalEntry",
    "ReevalReport",
    "ResourceLedger",
    "RetryableError",
    "Study",
    "StudyDirection",
    "Trial",
    "TrialPruned",
    "TrialState",
    "__version__",
    "create_study",
    "create_trial",
    "import_optuna_journal",
    "load_study",
    "pb2",
    "samplers",
    "schedulers",
];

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
        let module = support::run(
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
        assert_eq!(top, TOP_LEVEL_NAMES);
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
                "FreezeThaw",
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

/// The online tuners' half of the registry: their signatures and the
/// docstring that records what is deliberately left unbound.
#[test]
fn the_live_module_carries_the_online_tuner_signatures() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"online_registries",
            c"
import atune

online_signature = atune.OnlineTuner.__text_signature__
mabc_signature = atune.Mabc.__text_signature__
pbt_lite_signature = atune.PbtLite.__text_signature__
online_doc = atune.OnlineTuner.__doc__
",
        );
        let text = |name: &str| -> String { module.getattr(name).unwrap().extract().unwrap() };
        let online_signature = text("online_signature");
        let mabc_signature = text("mabc_signature");
        let pbt_lite_signature = text("pbt_lite_signature");
        let online_doc = text("online_doc");
        assert!(
            online_signature.starts_with("(clusters, *, direction=\"maximize\", seed=0"),
            "{online_signature}"
        );
        assert!(
            mabc_signature.starts_with("(window=..., exploration=...)"),
            "{mabc_signature}"
        );
        assert!(
            pbt_lite_signature.starts_with("(period, down=..., up=...)"),
            "{pbt_lite_signature}"
        );
        assert!(online_doc.contains("round_rng") && online_doc.contains("intentionally not bound"));
    });
}

#[test]
fn python_surface_named_constraints_and_directions() {
    crate::init_python();
    Python::attach(|py| {
        support::run(py, c"python_surface", c"\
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
fn trial_constraint_replay_keeps_source_schema_and_open_int_unit_steps() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"trial_contracts",
            cr#"
import atune

# A held-out evaluation reuses the finished source trial. Its test-only
# constraint must not establish binding metadata on that tune study.
source = atune.create_study(direction="minimize", n_test_seeds=1, seed=31)
source.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=1)
def held_out(trial):
    trial.set_constraint("test_limit", -0.25)
    return trial.suggest_float("x", 0.0, 1.0)
source.reevaluate(held_out, top_k=1)
replay_kept_schema_clean = "atune_py.constraint_keys" not in source.user_attrs
replay_kept_trial_clean = "atune_py.constraint_keys" not in source.trials[0].user_attrs
source_constraints = source.trials[0].constraints

# A different finished trial is not a replay of the live constrained trial;
# its schema must still be initialized.
schema_study = atune.create_study(direction="minimize", seed=32)
schema_study.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=1)
def constrained(trial):
    trial.set_constraint("live_limit", -0.5)
    return trial.suggest_float("x", 0.0, 1.0)
schema_study.optimize(constrained, n_trials=1)
live_constraint_keys = schema_study.user_attrs.get("atune_py.constraint_keys")

# The seed range names its spread; integer choices must retain unit spacing.
integer_study = atune.create_study(seed=87)
integer_values = []
def sample_integer(trial):
    value = trial.suggest_open_int("count", 0, 4)
    integer_values.append(value)
    return float(value)
integer_study.optimize(sample_integer, n_trials=12)
observed_odd_integer = any(value % 2 == 1 for value in integer_values)
"#,
        );
        let replay_kept_schema_clean: bool = module
            .getattr("replay_kept_schema_clean")
            .unwrap()
            .extract()
            .unwrap();
        let replay_kept_trial_clean: bool = module
            .getattr("replay_kept_trial_clean")
            .unwrap()
            .extract()
            .unwrap();
        let source_constraints: Option<Vec<f64>> = module
            .getattr("source_constraints")
            .unwrap()
            .extract()
            .unwrap();
        let observed_odd_integer: bool = module
            .getattr("observed_odd_integer")
            .unwrap()
            .extract()
            .unwrap();
        let live_constraint_keys: Option<Vec<String>> = module
            .getattr("live_constraint_keys")
            .unwrap()
            .extract()
            .unwrap();

        assert!(
            replay_kept_schema_clean,
            "held-out constraints must not set source schema"
        );
        assert!(
            replay_kept_trial_clean,
            "held-out metadata must not alter source trial"
        );
        assert_eq!(
            source_constraints, None,
            "held-out values are not tune constraints"
        );
        assert_eq!(live_constraint_keys, Some(vec!["live_limit".to_owned()]));
        assert!(
            observed_odd_integer,
            "integer open ranges retain unit-step choices"
        );
    });
}

#[test]
fn objective_constraint_flush_error_overrides_a_successful_return() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"objective_constraint_flush_success",
            c"
import atune

study = atune.create_study(seed=0)
study.optimize(lambda trial: (trial.set_constraint('limit', 0.0), 1.0)[1], n_trials=1)

try:
    study.optimize(lambda trial: (trial.set_constraint('other', 0.0), 2.0)[1], n_trials=1)
except atune.AtuneError as error:
    flush_error = str(error)
else:
    flush_error = None

last_state = study.trials[-1].state
",
        );
        let flush_error: Option<String> = module.getattr("flush_error").unwrap().extract().unwrap();
        let last_state: String = module.getattr("last_state").unwrap().extract().unwrap();
        assert!(
            flush_error
                .as_deref()
                .is_some_and(|message| message.contains("inconsistent constraint key set")),
            "constraint schema mismatch must escape optimize: {flush_error:?}"
        );
        assert_eq!(last_state, "failed");
    });
}

#[test]
fn objective_constraint_flush_error_overrides_pruned_and_paused_results() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"objective_constraint_flush_stops",
            c"
import atune

def mismatched_constraint_then_stop(stop):
    study = atune.create_study(seed=0)
    study.optimize(lambda trial: (trial.set_constraint('limit', 0.0), 1.0)[1], n_trials=1)

    def objective(trial):
        trial.set_constraint('other', 0.0)
        raise stop()

    try:
        study.optimize(objective, n_trials=1)
    except atune.AtuneError as error:
        flush_error = str(error)
    else:
        flush_error = None
    return flush_error, study.trials[-1].state

pruned_error, pruned_state = mismatched_constraint_then_stop(atune.Pruned)
paused_error, paused_state = mismatched_constraint_then_stop(atune.Paused)
",
        );
        for (error_name, state_name) in [
            ("pruned_error", "pruned_state"),
            ("paused_error", "paused_state"),
        ] {
            let error: Option<String> = module.getattr(error_name).unwrap().extract().unwrap();
            let state: String = module.getattr(state_name).unwrap().extract().unwrap();
            assert!(
                error
                    .as_deref()
                    .is_some_and(|message| message.contains("inconsistent constraint key set")),
                "constraint schema mismatch must replace the stop sentinel: {error:?}"
            );
            assert_eq!(state, "failed", "{error_name}");
        }
    });
}

/// `Wilcoxon(alpha=)` is validated when the scheduler is built: a level
/// outside the open interval `(0, 1)` — either endpoint, beyond it, or `NaN` —
/// raises the core error as `atune.AtuneError`, while an interior level builds.
#[test]
fn wilcoxon_refuses_an_alpha_outside_the_open_unit_interval() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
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

/// A retryable core error and an uncertain commit each raise their own
/// subclass of `AtuneError`, split as `Error::is_retryable` splits them, so a
/// caller can retry the first and must inspect state after the second; every
/// other error, `Backpressure` included, stays a plain `AtuneError`.
#[test]
fn retryable_and_uncertain_errors_raise_their_own_classes() {
    use crate::errors::{self, AtuneError, OutcomeUncertainError, RetryableError};
    use atune_facade::Error;

    crate::init_python();
    Python::attach(|py| {
        for error in [Error::LostRace, Error::LeaseLost] {
            let message = error.to_string();
            let raised = errors::err_to_py(error);
            assert!(raised.is_instance_of::<RetryableError>(py), "{message}");
            assert!(raised.is_instance_of::<AtuneError>(py), "{message}");
            assert!(
                !raised.is_instance_of::<OutcomeUncertainError>(py),
                "{message}"
            );
            assert_eq!(raised.value(py).to_string(), message);
        }
        let uncertain = errors::err_to_py(Error::OutcomeUncertain(
            "commit reported an I/O error".into(),
        ));
        assert!(uncertain.is_instance_of::<OutcomeUncertainError>(py));
        assert!(uncertain.is_instance_of::<AtuneError>(py));
        assert!(!uncertain.is_instance_of::<RetryableError>(py));
        assert_eq!(
            uncertain.value(py).to_string(),
            "outcome uncertain: commit reported an I/O error"
        );
        for error in [
            Error::Backpressure("outbox full".into()),
            Error::Conflict("trial is finished".into()),
            Error::Storage("disk full".into()),
        ] {
            let message = error.to_string();
            let raised = errors::err_to_py(error);
            assert!(raised.is_instance_of::<AtuneError>(py), "{message}");
            assert!(!raised.is_instance_of::<RetryableError>(py), "{message}");
            assert!(
                !raised.is_instance_of::<OutcomeUncertainError>(py),
                "{message}"
            );
        }

        let module = support::run(
            py,
            c"typed_errors",
            c"
import atune
hierarchy = [
    issubclass(atune.RetryableError, atune.AtuneError),
    issubclass(atune.OutcomeUncertainError, atune.AtuneError),
    issubclass(atune.OutcomeUncertainError, atune.RetryableError),
    issubclass(atune.RetryableError, atune.OutcomeUncertainError),
]
",
        );
        let hierarchy: Vec<bool> = module.getattr("hierarchy").unwrap().extract().unwrap();
        assert_eq!(hierarchy, [true, true, false, false]);
    });
}
