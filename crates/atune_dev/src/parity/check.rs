//! The gate itself: load the manifest, run every pair, collect every failure.

use core::result;
use std::env;
use std::path::Path;

use super::block::{self, Block, Side};
use super::manifest::{self, Manifest, Pair};
use super::{golden, runner};
use crate::error::{Error, Result};
use crate::generated_doc;

/// Runs the parity gate.
///
/// With `rust_golden`, only the Rust arms run and each is compared to its
/// committed golden. Otherwise both arms run and are compared to each other.
///
/// # Errors
///
/// Every failure, collected rather than short-circuited: one run should report
/// every disagreeing pair, not just the first.
pub fn check(rust_golden: bool) -> result::Result<(), Vec<Error>> {
    let root = generated_doc::repo_root();
    check_at_root(root, rust_golden)
}

/// Loads the gate inputs, checks every pair, then reports the aggregate result.
fn check_at_root(root: &Path, rust_golden: bool) -> result::Result<(), Vec<Error>> {
    let (manifest, blessing) = load_gate_inputs(root).map_err(|error| vec![error])?;

    let (checked, failures) = collect_pair_results(&manifest.pairs, |pair| {
        check_pair(root, pair, rust_golden, blessing)
    });
    report_gate_result(checked, failures, rust_golden)
}

/// Loads and validates the inputs used by a parity gate run.
fn load_gate_inputs(root: &Path) -> Result<(Manifest, bool)> {
    let manifest = Manifest::load(root)?;
    let blessing = golden::blessing(
        env::var_os(golden::BLESS).as_deref(),
        env::var_os("CI").as_deref(),
    )?;
    validate_pairs(&manifest.pairs)?;
    Ok((manifest, blessing))
}

/// Refuses a gate manifest with no pair to compare.
///
/// A gate with nothing to check is not a gate. An empty `[[pair]]` list (the
/// manifest emptied by a bad merge, or every pair moved to `unpaired`) printed
/// "0 pair(s) agree bit-for-bit" and exited 0, which reads in a CI log exactly
/// like the gate having run. `check_api_links.rs` was hardened against that
/// shape while these two were not.
fn validate_pairs(pairs: &[Pair]) -> Result<()> {
    if pairs.is_empty() {
        return Err(Error::manifest(
            Path::new(manifest::MANIFEST),
            "declares no `[[pair]]`, so the cross-language gate has nothing to compare and \
             would pass by having no work. The gate's whole claim is that the Rust and Python arms \
             agree bit for bit; a manifest with no pairs cannot make it."
                .to_owned(),
        ));
    }
    Ok(())
}

/// Runs one pair in the selected gate mode.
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

/// Formats the aggregate success line for the selected gate mode.
fn gate_success_message(checked: usize, rust_golden: bool) -> String {
    let what = if rust_golden {
        "Rust arm(s) match their golden"
    } else {
        "pair(s) agree bit-for-bit"
    };
    format!("{checked} {what}")
}

/// Runs both arms of one pair and compares their blocks.
fn check_across_languages(root: &Path, pair: &Pair) -> Result<()> {
    let (rust, python) = run_arms(root, pair)?;
    let fields = compare_arm_output(pair, &rust, &python)?;
    println!("{}", pair_success_message(&pair.name, fields));
    Ok(())
}

/// Runs both language arms and returns their raw output.
fn run_arms(root: &Path, pair: &Pair) -> Result<(String, String)> {
    runner::run_rust_arm(root, pair)
        .and_then(|rust| runner::run_python_arm(root, pair).map(|python| (rust, python)))
}

/// Parses and compares both arm outputs, returning their shared field count.
fn compare_arm_output(pair: &Pair, rust: &str, python: &str) -> Result<usize> {
    let left = Side {
        label: "the Rust arm".to_owned(),
        block: Block::parse(rust, &runner::rust_origin(pair))?,
    };
    let right = Side {
        label: "the Python arm".to_owned(),
        block: Block::parse(python, &runner::python_origin(pair))?,
    };
    let fields = left.block.field_count();
    block::compare(&pair.name, &left, &right, pair.compare)?;
    Ok(fields)
}

/// Formats a successful pair's progress line.
fn pair_success_message(name: &str, fields: usize) -> String {
    format!("{name}: {fields} fields agree across the binding")
}

#[cfg(test)]
mod tests {
    use super::{
        collect_pair_results, compare_arm_output, gate_success_message, load_gate_inputs,
        pair_success_message, report_gate_result, validate_pairs,
    };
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
        let error = validate_pairs(&[]).unwrap_err();

        assert!(error.to_string().contains("declares no `[[pair]]`"));
    }

    #[test]
    fn accepts_a_manifest_with_pairs() {
        validate_pairs(&[pair("rastrigin")]).unwrap();
    }

    #[test]
    fn loads_nonempty_gate_inputs_without_running_arms() {
        let root = generated_doc::repo_root();
        let (manifest, _) = load_gate_inputs(root).unwrap();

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
        let (checked, failures) = collect_pair_results(&pairs, |pair| {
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
            gate_success_message(3, true),
            "3 Rust arm(s) match their golden"
        );
        assert_eq!(
            gate_success_message(3, false),
            "3 pair(s) agree bit-for-bit"
        );
        assert_eq!(
            pair_success_message("rastrigin", 8),
            "rastrigin: 8 fields agree across the binding"
        );
    }

    #[test]
    fn report_gate_result_returns_all_failures() {
        let failures = vec![
            Error::arm("first".to_owned(), "one".to_owned()),
            Error::arm("second".to_owned(), "two".to_owned()),
        ];
        let result = report_gate_result(0, failures, false);
        let Err(failures) = result else {
            panic!("expected pair failures");
        };
        assert_eq!(failures.len(), 2);
    }

    #[test]
    fn compares_matching_arm_output_and_returns_field_count() -> Result<()> {
        assert_eq!(
            compare_arm_output(&pair("rastrigin"), &printed("1.5"), &printed("1.5"))?,
            8
        );
        Ok(())
    }

    #[test]
    fn rejects_arm_output_that_disagrees() {
        let error =
            compare_arm_output(&pair("rastrigin"), &printed("1.5"), &printed("2.5")).unwrap_err();
        assert!(error.to_string().contains("disagree on `best.value`"));
    }
}
