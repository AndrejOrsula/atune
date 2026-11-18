//! The `FreezeThaw` scheduler: pause, thaw from the checkpoint, and keywords.
//!
//! The scenario is `atune_bench`'s `freeze_thaw_oracle` seam: five curves,
//! seed 7, twelve steps, the bench's own `SplitMix64` noise recomputed in Python.

use pyo3::prelude::{PyAnyMethods, PyDictMethods, Python};
use pyo3::types::PyDict;
use std::ffi::{CStr, CString};

/// The seam scenario, run under the scheduler `SCHEDULER` names in globals;
/// `CATCH` is `optimize`'s `catch=` tuple.
const SEAM: &CStr = cr#"
import math
import atune

MASK = (1 << 64) - 1

def splitmix64(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)

def unit_noise(number, step):
    seed = splitmix64(7 ^ splitmix64(number + 1))
    hashed = splitmix64(seed ^ splitmix64(step + 0x9E3779B9))
    return 2.0 * ((hashed >> 11) / float(1 << 53)) - 1.0

CURVES = [(0.75, 2.0, 0.0), (0.98, 0.10, 0.15), (0.50, 2.0, 0.0),
          (0.75, 2.0, 0.0), (0.50, 2.0, 0.0)]

def value_at(number, step):
    asymptote, rate, noise = CURVES[number]
    trend = asymptote * (1.0 - math.exp(-rate * step))
    return trend if noise == 0.0 else noise * unit_noise(number, step) + trend

paused = set()
resumed = set()

def objective(trial):
    start = trial.parent_step
    if start is not None:
        resumed.add(trial.number)
    for step in range((start or 0) + 1, 13):
        trial.record_checkpoint(step, f"ckpt/{trial.number}/{step}")
        try:
            trial.report(value_at(trial.number, step), step)
        except atune.Paused:
            paused.add(trial.number)
            raise
    return value_at(trial.number, 12)

study = atune.create_study(direction="maximize", scheduler=SCHEDULER, seed=7)
study.optimize(objective, n_trials=5, catch=CATCH)
paused = sorted(paused)
resumed = sorted(resumed)
states = [trial.state for trial in sorted(study.trials, key=lambda t: t.number)]
"#;

/// Runs [`SEAM`] under the scheduler built by the Python expression
/// `scheduler`, returning `(paused, resumed, states)`.
fn run_seam(scheduler: &str) -> (Vec<u64>, Vec<u64>, Vec<String>) {
    crate::init_python();
    Python::attach(|py| {
        let globals = PyDict::new(py);
        let build = CString::new(format!(
            "import atune\nSCHEDULER = {scheduler}\nCATCH = (atune.AtuneError,)"
        ))
        .unwrap_or_else(|error| panic!("scheduler expression: {error}"));
        py.run(&build, Some(&globals), None)
            .unwrap_or_else(|error| panic!("python raised:\n{error}"));
        py.run(SEAM, Some(&globals), None)
            .unwrap_or_else(|error| panic!("python raised:\n{error}"));
        let read = |name: &str| {
            globals
                .get_item(name)
                .ok()
                .flatten()
                .unwrap_or_else(|| panic!("{name} is not set"))
        };
        (
            read("paused").extract().unwrap_or_default(),
            read("resumed").extract().unwrap_or_default(),
            read("states").extract().unwrap_or_default(),
        )
    })
}

/// The Rust oracle's exact sets through the Python binding: the slow winner
/// and both deceptive trials freeze, only the winner thaws and completes.
#[test]
fn freeze_thaw_freezes_and_thaws_the_oracle_sets() {
    let (paused, resumed, states) = run_seam("atune.schedulers.FreezeThaw(1, kappa=4.0)");
    assert_eq!(paused, [1, 2, 4]);
    assert_eq!(resumed, [1]);
    assert_eq!(
        states,
        ["complete", "complete", "paused", "complete", "paused"]
    );
}

/// The default `kappa=1.0` leaves the winner frozen: its optimism is what
/// `kappa=4.0` buys, so the keyword reaches the Rust builder.
#[test]
fn freeze_thaw_default_kappa_does_not_thaw_the_winner() {
    let (paused, resumed, _) = run_seam("atune.schedulers.FreezeThaw(1)");
    assert_eq!(paused, [1, 2, 4]);
    assert!(resumed.is_empty(), "resumed {resumed:?}");
}

/// `min_points` beyond the run length means no curve is ever modelled, so
/// nothing freezes.
#[test]
fn freeze_thaw_min_points_gates_the_model() {
    let (paused, resumed, states) =
        run_seam("atune.schedulers.FreezeThaw(1, kappa=4.0, min_points=13)");
    assert!(
        paused.is_empty() && resumed.is_empty(),
        "{paused:?} {resumed:?}"
    );
    assert_eq!(states, ["complete"; 5]);
}

/// A reduction factor no field of five can satisfy keeps only the best
/// reporter running, so more trials freeze than under the default.
#[test]
fn freeze_thaw_reduction_factor_reaches_the_rule() {
    let (paused, _, _) =
        run_seam("atune.schedulers.FreezeThaw(1, kappa=4.0, reduction_factor=1000)");
    assert_ne!(paused, [1, 2, 4], "reduction_factor=1000 changed nothing");
}

/// `objective` reaches the Rust builder: an index outside a single-objective
/// study selects no curve, so the core never pauses and every trial completes
/// (the study loop does not fail a trial over the scheduler's refusal).
#[test]
fn freeze_thaw_objective_selects_the_modelled_curve() {
    let (paused, _, states) = run_seam("atune.schedulers.FreezeThaw(1, objective=1)");
    assert!(paused.is_empty(), "{paused:?}");
    assert_eq!(states, ["complete"; 5]);
}

/// A zero interval is the core `InvalidSpace` error, raised as `AtuneError`.
#[test]
fn freeze_thaw_zero_interval_raises_atune_error() {
    crate::init_python();
    Python::attach(|py| {
        let module = super::support::run(
            py,
            c"freeze_thaw_zero",
            c"
import atune
try:
    atune.schedulers.FreezeThaw(0)
except atune.AtuneError as error:
    raised = type(error).__name__
    message = str(error)
",
        );
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        assert_eq!(raised, "AtuneError");
        assert!(message.contains("FreezeThaw interval"), "{message}");
    });
}
