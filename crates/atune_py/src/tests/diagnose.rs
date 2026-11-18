//! `Study.diagnose`: the `atune doctor` engine through the Python binding.

use crate::errors::AtuneError;
use crate::test_support::TempDir;
use atune_facade::StudyReader;
use atune_facade::auto_sampler::SamplerChoice;
use atune_facade::diagnose::Diagnosis;
use pyo3::prelude::{PyAnyMethods, PyDictMethods, Python};
use pyo3::types::PyDict;

/// Python writes the `diagnose` boundary-pressure fixture to a journal and
/// diagnoses it; the result equals what `atune doctor --format json` computes
/// on that journal (a read-only reader's snapshot), with and without a sampler.
#[test]
fn diagnose_matches_the_doctor_engine_on_the_same_journal() {
    crate::init_python();
    let dir = TempDir::new("diagnose");
    let path = dir.join("study.atj");
    let spec = path.to_str().unwrap_or_else(|| panic!("utf-8 path"));
    let (plain, tpe): (String, String) = Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("path", spec).unwrap();
        py.run(
            cr#"
import json
import atune
DIST = {"kind": "float", "low": 0.0, "high": 100.0}
study = atune.create_study(direction="minimize", storage=path, seed=0)
study.add_trials(
    atune.create_trial(value=float(i), params={"lr": 99.0 if i < 4 else 50.0},
                       distributions={"lr": DIST})
    for i in range(16)
)
plain = json.dumps(study.diagnose())
tpe = json.dumps(study.diagnose(sampler="tpe"))
del study
"#,
            Some(&globals),
            None,
        )
        .unwrap_or_else(|error| panic!("python raised:\n{error}"));
        let read = |name: &str| -> String {
            globals
                .get_item(name)
                .ok()
                .flatten()
                .and_then(|value| value.extract().ok())
                .unwrap_or_else(|| panic!("{name} is not a string"))
        };
        (read("plain"), read("tpe"))
    });

    let storage = atune_facade::open_storage_read_only(spec).unwrap();
    let reader = StudyReader::try_new_with_storage(storage).unwrap();
    for (python, sampler) in [(plain, None), (tpe, Some(SamplerChoice::Tpe))] {
        let rust =
            serde_json::to_value(Diagnosis::compute_snapshot(reader.snapshot(), sampler)).unwrap();
        let python: serde_json::Value = serde_json::from_str(&python).unwrap();
        assert_eq!(python, rust, "sampler {sampler:?}");
        assert_eq!(rust["findings"][0]["rule"]["kind"], "BoundaryPressure");
    }
}

/// Every `atune doctor --sampler` spelling maps to its `SamplerChoice`, and
/// anything else is an `AtuneError`.
#[test]
fn diagnose_sampler_names_follow_the_cli() {
    use crate::convert;
    for (name, choice) in [
        ("random", SamplerChoice::Random),
        ("tpe", SamplerChoice::Tpe),
        ("qmc", SamplerChoice::Qmc),
        ("grid", SamplerChoice::Grid),
        ("nsga2", SamplerChoice::Nsga2),
        ("gp", SamplerChoice::GpEi),
        ("cmaes", SamplerChoice::Cmaes),
    ] {
        assert_eq!(
            convert::sampler_choice_from_str(name).ok(),
            Some(choice),
            "{name}"
        );
    }
    crate::init_python();
    Python::attach(|py| {
        let error = convert::sampler_choice_from_str("Tpe").err();
        assert!(
            error.is_some_and(|error| error.is_instance_of::<AtuneError>(py)),
            "an unknown sampler name is an AtuneError"
        );
    });
}
