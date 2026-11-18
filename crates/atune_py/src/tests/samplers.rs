//! Sampler constructors, their keywords and their seeding rules.

use pyo3::prelude::{PyAnyMethods, Python};

use super::support;
use atune_facade::auto_sampler;

/// 10. Each of `Qmc`/`Dehb`/`CmaEs` drives a small single-objective study, and
///     `Nsga2` a two-objective one, without error.
#[test]
fn new_samplers_each_drive_a_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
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
        let module = support::run(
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
#[expect(
    clippy::too_many_lines,
    reason = "one embedded Python test exercises the related opt-in bindings"
)]
fn opt_in_keywords_bind_and_keep_their_defaults() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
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
        let module = support::run(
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
        let module = support::run(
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

/// CMA-ES warm start (`CmaEs(source_trials=...)`) and the auto router's GP
/// cost budget (`Auto(gp_cost_budget=...)`): each drives a study, an unbounded
/// budget reproduces the default `Auto` pick, and the documented calibration
/// matches Rust's `DEFAULT_GP_COST_BUDGET`.
#[test]
fn cma_warm_start_and_auto_cost_budget_bind() {
    assert_eq!(
        auto_sampler::DEFAULT_GP_COST_BUDGET,
        17_301_504,
        "the `Auto` docstring quotes this value"
    );
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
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
        let module = support::run(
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
        let module = support::run(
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
