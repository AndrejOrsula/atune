//! Interpreter selection for pinned Optuna interoperability tests.

use std::env;
use std::ffi::OsString;
use std::path::Path;
use std::process::Command;

fn python() -> OsString {
    env::var_os("ATUNE_OPTUNA_PYTHON").unwrap_or_else(|| "python3".into())
}

pub(super) fn pinned_python() -> OsString {
    let interpreter = python();
    let output = Command::new(&interpreter)
        .args(["-c", "import optuna; assert optuna.__version__ == '5.1.0', 'expected Optuna 5.1.0, got ' + optuna.__version__; print(optuna.__version__)"])
        .output()
        .expect("run ATUNE_OPTUNA_PYTHON from .github/release/python-interop-requirements.txt");
    assert!(
        output.status.success(),
        "pinned Optuna 5.1.0 environment required ({}): {}",
        Path::new(&interpreter).display(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "5.1.0");
    interpreter
}
