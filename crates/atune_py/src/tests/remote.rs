//! `create_study(storage="atune://host:port")` and `load_study` over the
//! facade's remote client: the Python binding of the `atune://` spec.

use std::net::TcpListener;
use std::sync::Arc;

use atune_facade::{MemStorage, Storage, StudyReader, remote};
use pyo3::prelude::{PyAnyMethods, PyDictMethods, Python};
use pyo3::types::PyDict;
use std::thread;

/// A Python study on an in-process `atune serve` loop writes through to the
/// served backend: the trials Rust reads straight from that backend are the
/// ones Python reported, a reopen through `load_study` continues the
/// numbering, a typed categorical choice comes back as an `int`, and a second
/// `create_study` on the served storage raises `AtuneError`.
///
/// The server thread runs `serve`'s endless accept loop and lives until the
/// test process exits; it listens on an ephemeral loopback port only.
#[test]
fn a_python_study_runs_on_an_atune_server() {
    let served: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let spec = format!("atune://{}", listener.local_addr().unwrap());
    let backend = Arc::clone(&served);
    thread::spawn(move || remote::serve(backend, listener));

    crate::init_python();
    let (values, widths, refused): (Vec<f64>, Vec<i64>, String) = Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("spec", &spec).unwrap();
        py.run(
            cr#"
import atune
def objective(trial):
    x = trial.suggest_float("x", -1.0, 1.0)
    return x + trial.suggest_categorical("width", [32, 64])
study = atune.create_study(direction="maximize", storage=spec, seed=3, name="served")
study.optimize(objective, n_trials=3)
del study
resumed = atune.load_study(spec)
resumed.optimize(objective, n_trials=1)
values = [trial.value for trial in resumed.trials]
widths = [trial.params["width"] for trial in resumed.trials]
assert [trial.number for trial in resumed.trials] == [0, 1, 2, 3]
assert all(type(width) is int for width in widths)
del resumed
try:
    atune.create_study(storage=spec)
    refused = "accepted"
except atune.AtuneError as error:
    refused = type(error).__name__
"#,
            Some(&globals),
            None,
        )
        .unwrap_or_else(|error| panic!("python raised:\n{error}"));
        let read = |name: &str| globals.get_item(name).unwrap().unwrap();
        (
            read("values").extract().unwrap(),
            read("widths").extract().unwrap(),
            read("refused").extract().unwrap(),
        )
    });
    assert_eq!(refused, "AtuneError");

    let reader = StudyReader::try_new_with_storage(served).unwrap();
    let trials: Vec<_> = reader.snapshot().view().all().collect();
    let stored: Vec<f64> = trials
        .iter()
        .map(|trial| trial.values.as_deref().unwrap()[0])
        .collect();
    assert_eq!(stored, values);
    assert_eq!(widths.len(), 4);
    assert!(widths.iter().all(|width| [32, 64].contains(width)));
}
