//! Loads the parity manifest, runs each pair, and collects failures.

use core::result;
use std::env;
use std::path::Path;

use super::block::{self, Block, Side};
use super::manifest::{self, Manifest, Pair};
use super::{golden, runner};
use crate::error::{Error, Result};
use crate::generated_doc;

/// Compares the examples listed in the parity manifest.
///
/// With `rust_golden`, only Rust examples run and are compared with saved output.
/// Otherwise, both examples run and their output is compared.
///
/// # Errors
///
/// Returns every failure so one run reports all pairs that disagree.
pub fn check(rust_golden: bool) -> result::Result<(), Vec<Error>> {
    let root = generated_doc::repo_root();
    check_at_root(root, rust_golden)
}

/// Loads the inputs, checks each pair, and reports the result.
fn check_at_root(root: &Path, rust_golden: bool) -> result::Result<(), Vec<Error>> {
    let (manifest, blessing) = load_gate_inputs(root).map_err(|error| vec![error])?;

    let (checked, failures) = collect_pair_results(&manifest.pairs, |pair| {
        check_pair(root, pair, rust_golden, blessing)
    });
    report_gate_result(checked, failures, rust_golden)
}

/// Loads and validates the parity check inputs.
fn load_gate_inputs(root: &Path) -> Result<(Manifest, bool)> {
    let manifest = Manifest::load(root)?;
    let blessing = golden::blessing(
        env::var_os(golden::BLESS).as_deref(),
        env::var_os("CI").as_deref(),
    )?;
    validate_pairs(&manifest.pairs)?;
    Ok((manifest, blessing))
}

/// Requires at least one pair in the manifest.
///
/// An empty pair list can make CI pass without checking anything. Require at
/// least one pair so a successful run means examples were compared.
fn validate_pairs(pairs: &[Pair]) -> Result<()> {
    if pairs.is_empty() {
        return Err(Error::manifest(
            Path::new(manifest::MANIFEST),
            "declares no `[[pair]]` entries; check-parity needs at least one pair to compare."
                .to_owned(),
        ));
    }
    Ok(())
}

/// Runs one pair in the selected comparison mode.
fn check_pair(root: &Path, pair: &Pair, rust_golden: bool, blessing: bool) -> Result<()> {
    if rust_golden {
        golden::check_against_golden(root, pair, blessing)
    } else {
        check_across_languages(root, pair)
    }
}

/// Runs every pair, counting successes while retaining every failure in order.
fn collect_pair_results(
    pairs: &[Pair],
    mut run_pair: impl FnMut(&Pair) -> Result<()>,
) -> (usize, Vec<Error>) {
    let mut checked = 0;
    let mut failures = Vec::new();
    for pair in pairs {
        match run_pair(pair) {
            Ok(()) => checked += 1,
            Err(error) => failures.push(error),
        }
    }
    (checked, failures)
}

/// Prints the same aggregate success line or returns all pair failures.
fn report_gate_result(
    checked: usize,
    failures: Vec<Error>,
    rust_golden: bool,
) -> result::Result<(), Vec<Error>> {
    if !failures.is_empty() {
        return Err(failures);
    }
    println!("{}", gate_success_message(checked, rust_golden));
    Ok(())
}

/// Formats the success line for the selected comparison mode.
fn gate_success_message(checked: usize, rust_golden: bool) -> String {
    let what = if rust_golden {
        "Rust example(s) match saved output"
    } else {
        "example pair(s) pass their declared comparison"
    };
    format!("{checked} {what}")
}

/// Runs both examples in one pair and compares their output blocks.
fn check_across_languages(root: &Path, pair: &Pair) -> Result<()> {
    let (rust, python) = run_arms(root, pair)?;
    let fields = compare_arm_output(pair, &rust, &python)?;
    println!("{}", pair_success_message(&pair.name, fields));
    Ok(())
}

/// Runs the Rust and Python examples and returns their output.
fn run_arms(root: &Path, pair: &Pair) -> Result<(String, String)> {
    runner::run_rust_arm(root, pair)
        .and_then(|rust| runner::run_python_arm(root, pair).map(|python| (rust, python)))
}

/// Parses and compares both outputs, returning their shared field count.
fn compare_arm_output(pair: &Pair, rust: &str, python: &str) -> Result<usize> {
    let left = Side {
        label: "the Rust example".to_owned(),
        block: Block::parse(rust, &runner::rust_origin(pair))?,
    };
    let right = Side {
        label: "the Python example".to_owned(),
        block: Block::parse(python, &runner::python_origin(pair))?,
    };
    let fields = left.block.field_count();
    block::compare(&pair.name, &left, &right, pair.compare)?;
    Ok(fields)
}

/// Formats a successful pair's progress line.
fn pair_success_message(name: &str, fields: usize) -> String {
    format!("{name}: {fields} fields pass comparison between the Rust and Python examples")
}

#[cfg(test)]
mod tests {
    use crate::error::{Error, Result};
    use crate::generated_doc;
    use crate::parity::block::Compare;
    use crate::parity::manifest::Pair;

    fn pair(name: &str) -> Pair {
        Pair {
            name: name.to_owned(),
            rust: name.to_owned(),
            python: format!("{name}.py"),
            compare: Compare::ParityBlock,
            args: Vec::new(),
        }
    }

    #[test]
    fn refuses_a_manifest_with_no_pairs() {
        let error = super::validate_pairs(&[]).unwrap_err();

        assert!(error.to_string().contains("declares no `[[pair]]`"));
    }

    #[test]
    fn accepts_a_manifest_with_pairs() {
        super::validate_pairs(&[pair("rastrigin")]).unwrap();
    }

    #[test]
    fn loads_nonempty_inputs_without_running_examples() {
        let root = generated_doc::repo_root();
        let (manifest, _) = super::load_gate_inputs(root).unwrap();

        assert!(!manifest.pairs.is_empty());
    }

    fn printed(value: &str) -> String {
        format!(
            "atune-parity/1\nstudy: rastrigin\nseed: 42\ntrials: 256\nsampler: Random\n\
             best.number: 151\nbest.value: {value}\nbest.param.x: 0.25\nbest.param.y: -0.5\n"
        )
    }

    #[test]
    fn collects_every_pair_failure_and_counts_successes() {
        let pairs = [pair("first"), pair("failed"), pair("last_failed")];
        let (checked, failures) = super::collect_pair_results(&pairs, |pair| {
            if pair.name == "first" {
                Ok(())
            } else {
                Err(Error::arm(pair.name.clone(), "test failure".to_owned()))
            }
        });

        assert_eq!(checked, 1);
        assert_eq!(failures.len(), 2);
        assert!(failures[0].to_string().contains("test failure"));
    }

    #[test]
    fn reports_success_messages_for_both_gate_modes() {
        assert_eq!(
            super::gate_success_message(3, true),
            "3 Rust example(s) match saved output"
        );
        assert_eq!(
            super::gate_success_message(3, false),
            "3 example pair(s) pass their declared comparison"
        );
        assert_eq!(
            super::pair_success_message("rastrigin", 8),
            "rastrigin: 8 fields pass comparison between the Rust and Python examples"
        );
    }

    #[test]
    fn report_gate_result_returns_all_failures() {
        let failures = vec![
            Error::arm("first".to_owned(), "one".to_owned()),
            Error::arm("second".to_owned(), "two".to_owned()),
        ];
        let result = super::report_gate_result(0, failures, false);
        let Err(failures) = result else {
            panic!("expected pair failures");
        };
        assert_eq!(failures.len(), 2);
    }

    #[test]
    fn compares_matching_arm_output_and_returns_field_count() -> Result<()> {
        assert_eq!(
            super::compare_arm_output(&pair("rastrigin"), &printed("1.5"), &printed("1.5"))?,
            8
        );
        Ok(())
    }

    #[test]
    fn rejects_arm_output_that_disagrees() {
        let error = super::compare_arm_output(&pair("rastrigin"), &printed("1.5"), &printed("2.5"))
            .unwrap_err();
        assert!(error.to_string().contains("disagree on `best.value`"));
    }
}
