//! Execution helpers for parity examples.

use std::path::Path;
use std::process::Command;

use super::manifest::{self, Pair};
use crate::error::{Error, Result};
use crate::generated_doc;
use core::result;
use std::ffi::OsString;
use std::{env, fs, io};
use toml_edit::DocumentMut;

/// Runs every Rust example, including examples not listed in a pair.
/// The listing descends into subdirectories; an empty directory is an error.
///
/// # Errors
///
/// One entry per example that did not exit 0, collected. One entry, too, if the
/// directory holds no example at all.
pub fn run_examples() -> result::Result<(), Vec<Error>> {
    let root = generated_doc::repo_root();
    let mut names = match manifest::rust_sources(root) {
        Ok(found) => found
            .into_iter()
            .filter_map(|relative| relative.strip_suffix(".rs").map(str::to_owned))
            .collect::<Vec<_>>(),
        Err(error) => return Err(vec![error]),
    };
    names.sort();

    // Do not report success when there are no examples to run.
    if names.is_empty() {
        return Err(vec![Error::io(
            Path::new(manifest::RUST_DIR),
            io::Error::new(
                io::ErrorKind::NotFound,
                "no Rust examples found; `run-examples` needs at least one.",
            ),
        )]);
    }

    let mut failures = Vec::new();
    for name in &names {
        match cargo_example(root, name, &[]) {
            Ok(_) => println!("ran examples/rust/{name}.rs"),
            Err(error) => failures.push(error),
        }
    }
    if failures.is_empty() {
        println!("{} example(s) ran", names.len());
        Ok(())
    } else {
        Err(failures)
    }
}

/// Command used to run a Rust example.
pub(super) fn rust_origin(pair: &Pair) -> String {
    format!("cargo run -p atune --example {}", pair.rust)
}

/// Command used to run a Python example.
pub(super) fn python_origin(pair: &Pair) -> String {
    format!("python {}/{}", manifest::PYTHON_DIR, pair.python)
}

/// Runs a Rust example and returns its output.
pub(super) fn run_rust_arm(root: &Path, pair: &Pair) -> Result<String> {
    cargo_example(root, &pair.rust, &pair.args)
}

/// The facade's manifest, where an example declares the features it needs.
const FACADE_MANIFEST: &str = "crates/atune/Cargo.toml";

/// The features an example declares through `[[example]] required-features`.
///
/// An example needing a feature declares it with `required-features` in
/// `crates/atune/Cargo.toml`, and the runner must pass them. Running an example
/// that requires features without them fails with
/// `target '<name>' in package 'atune' requires the features: '<feature>'`.
/// Reading the manifest avoids enabling unrelated features such as `faer` or
/// compiling bundled `SQLite` when an example needs neither.
///
/// A manifest that cannot be read or parsed yields no features rather than an
/// error: the caller is about to run `cargo`, which will produce a far better
/// message than anything this function could invent.
fn required_features(root: &Path, example: &str) -> Vec<String> {
    let Ok(text) = fs::read_to_string(root.join(FACADE_MANIFEST)) else {
        return Vec::new();
    };
    let Ok(document) = text.parse::<DocumentMut>() else {
        return Vec::new();
    };
    let Some(entries) = document
        .get("example")
        .and_then(|item| item.as_array_of_tables())
    else {
        return Vec::new();
    };
    for entry in entries {
        if entry.get("name").and_then(|item| item.as_str()) != Some(example) {
            continue;
        }
        return entry
            .get("required-features")
            .and_then(|item| item.as_array())
            .map(|array| {
                array
                    .iter()
                    .filter_map(|value| value.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
    }
    Vec::new()
}

/// Runs `cargo run -q -p atune --example <name>` and returns its stdout.
fn cargo_example(root: &Path, name: &str, args: &[String]) -> Result<String> {
    let features = required_features(root, name);
    let origin = if features.is_empty() {
        format!("cargo run -p atune --example {name}")
    } else {
        format!(
            "cargo run -p atune --features {} --example {name}",
            features.join(",")
        )
    };
    let mut command = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    command
        .current_dir(root)
        .args(["run", "-q", "-p", "atune", "--example", name]);
    if !features.is_empty() {
        command.args(["--features", &features.join(",")]);
    }
    if !args.is_empty() {
        command.arg("--");
        command.args(args);
    }
    capture(command, &origin)
}

/// Runs a Python example and returns its output.
pub(super) fn run_python_arm(root: &Path, pair: &Pair) -> Result<String> {
    let origin = python_origin(pair);
    let mut command = Command::new(python_program());
    command
        .current_dir(root)
        .arg(format!("{}/{}", manifest::PYTHON_DIR, pair.python));
    command.args(&pair.args);
    capture(command, &origin)
}

/// The Python interpreter used for the examples.
///
/// Uses `PYTHON` when set, so a caller can select the interpreter with the wheel.
fn python_program() -> OsString {
    env::var_os("PYTHON").unwrap_or_else(|| "python3".into())
}

/// Runs a command, requiring exit 0 and returning its stdout.
fn capture(mut command: Command, origin: &str) -> Result<String> {
    let output = command.output().map_err(|source| {
        Error::arm(origin.to_owned(), format!("could not be started: {source}"))
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let mut tail: Vec<&str> = stderr.lines().rev().take(6).collect();
        tail.reverse();
        return Err(Error::arm(
            origin.to_owned(),
            format!(
                "exited with {}. Last stderr lines:\n{}",
                output.status,
                tail.join("\n")
            ),
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}
