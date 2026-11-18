//! Shared embedded-Python execution helpers.

use pyo3::prelude::{Bound, Python};
use pyo3::types::PyModule;
use std::env;
use std::ffi::CStr;

/// Runs `code` as a fresh module named `name` and returns it for attribute
/// reads. Panics (failing the test) if the code raises.
pub(super) fn run<'py>(py: Python<'py>, name: &CStr, code: &CStr) -> Bound<'py, PyModule> {
    PyModule::from_code(py, code, c"test.py", name)
        .unwrap_or_else(|error| panic!("python raised:\n{error}"))
}

/// Whether `numpy`, which `trials_dataframe()` needs, is importable.
///
/// Outside CI a missing numpy skips `what` with a notice. CI installs it
/// (`.github/release/python-runtime-requirements.txt`), so there a missing
/// numpy fails the test rather than letting it pass without running.
pub(super) fn numpy_or_skip(py: Python<'_>, what: &str) -> bool {
    if py.import("numpy").is_ok() {
        return true;
    }
    assert!(
        env::var_os("CI").is_none(),
        "{what} needs numpy, which CI installs, and numpy is not importable"
    );
    eprintln!("skipping {what}: numpy is not importable");
    false
}
