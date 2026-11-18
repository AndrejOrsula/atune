//! Categorical parameters: typed choices and their read-back.

use pyo3::prelude::{PyAnyMethods, Python};

use super::support;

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
        let module = support::run(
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
            None => assert!(
                !support::numpy_or_skip(py, "the dataframe half"),
                "trials_dataframe raised ImportError although numpy is importable"
            ),
        }
    });
}

#[test]
fn mixed_categorical_choices_preserve_each_scalar_type() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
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
        let module = support::run(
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
