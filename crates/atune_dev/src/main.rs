#![forbid(unsafe_code)]
//! `atune_dev` — the repository's own developer tool, reached as `cargo dev`.
//!
//! It writes the generated reference pages and, in `--mode check`, fails when one
//! has drifted from the code it describes. Drift is a red build, not a
//! stale page:
//!
//! ```console
//! cargo dev generate-all --mode write     # regenerate (developer)
//! cargo dev generate-all --mode check     # fail on drift (CI)
//! cargo dev generate-all --mode dry-run   # print to stdout
//! ```
//!
//! The crate is `publish = false` and is never a dependency of anything shipped.

mod check_api_links;
mod check_guide_links;
mod check_lints;
mod error;
mod generate_all;
mod generated_doc;
mod generators;
mod markdown;
mod parity;
mod rust_source;
#[cfg(test)]
mod test_support;

use clap::{Parser, Subcommand};
use core::result::Result;
use error::Error;
use generated_doc::Mode;
use std::path::PathBuf;
use std::process::ExitCode;

/// The developer tool's command line.
#[derive(Debug, Parser)]
#[command(name = "cargo dev", version, about, long_about = None)]
struct Dev {
    /// The task to run.
    #[command(subcommand)]
    task: Task,
}

/// The tasks.
#[derive(Debug, Subcommand)]
enum Task {
    /// Write, check or print every generated documentation page.
    GenerateAll {
        /// What to do with the pages.
        #[arg(long, value_enum)]
        mode: Mode,
    },
    /// Compare the results of paired Rust and Python examples.
    ///
    /// By default, both examples in each `examples/parity.toml` pair run; their
    /// `atune-parity/1` result blocks are compared. Requires the Python wheel.
    /// `--rust-golden` runs only Rust examples and compares their results with
    /// saved Rust output. Requires the workspace.
    ///
    /// If the loader reports missing `libpython3.NN.so.1.0`, set
    /// `LD_LIBRARY_PATH` to Python's library directory. `atune_python` embeds
    /// Python and needs that shared library when this command starts. For `uv`
    /// or `pyenv` interpreters, use:
    ///
    /// ```text
    /// LD_LIBRARY_PATH=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))') \
    ///     cargo dev check-parity
    /// ```
    ///
    CheckParity {
        /// Compare each Rust example's result with saved Rust output.
        #[arg(long)]
        rust_golden: bool,
    },
    /// Run every example in `examples/rust/`.
    RunExamples,
    /// Check API-map links against built rustdoc and site output.
    ///
    /// Checks that each `rust:` path exists in rustdoc, every facade page is
    /// claimed by the map, and each `python:` or `cli:` anchor exists on its page.
    /// This needs a rustdoc tree and a built site.
    CheckApiLinks {
        /// The rustdoc tree. Defaults to `cargo metadata`'s target directory
        /// plus `/doc`, including when `CARGO_TARGET_DIR` is set.
        #[arg(long, value_name = "DIR")]
        doc_dir: Option<PathBuf>,
        /// The built site. Defaults to `site/`.
        #[arg(long, value_name = "DIR")]
        site_dir: Option<PathBuf>,
    },
    /// Check that guide citations point to existing pages.
    ///
    /// Checks doc comments, READMEs, and runtime messages for stale `blob/main`
    /// links, invalid site-absolute citations, and generated pages that could use
    /// a verifiable page-relative link. Needs no build artefact.
    CheckGuideLinks,
    /// Check that `atune_py`'s lint settings match the workspace and that its
    /// unsafe blocks match the recorded inventory.
    CheckLints,
}

fn main() -> ExitCode {
    let dev = Dev::parse();
    let (result, noun) = run_task(dev.task);
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(failures) => {
            for failure in &failures {
                eprintln!("error: {failure}");
            }
            eprintln!("atune_dev: {} {noun} need attention", failures.len());
            ExitCode::FAILURE
        }
    }
}

fn run_task(task: Task) -> (Result<(), Vec<Error>>, &'static str) {
    match task {
        Task::GenerateAll { mode } => (generate_all::run(mode), "generated page(s)"),
        Task::CheckParity { rust_golden } => (
            parity::check(rust_golden),
            if rust_golden {
                "Rust example(s)"
            } else {
                "example pair(s)"
            },
        ),
        Task::RunExamples => (parity::run_examples(), "example(s)"),
        Task::CheckApiLinks { doc_dir, site_dir } => (
            check_api_links::check(doc_dir, site_dir),
            "api-link target(s)",
        ),
        Task::CheckGuideLinks => (check_guide_links::run(), "guide citation(s)"),
        Task::CheckLints => (check_lints::run(), "lint-mirror finding(s)"),
    }
}

#[cfg(test)]
mod tests {
    use super::{Dev, Task, run_task};
    use crate::generated_doc::Mode;
    use crate::test_support::TempDir;
    use clap::Parser;

    #[test]
    fn parses_the_documented_command_and_options() {
        let dev = Dev::try_parse_from(["cargo dev", "check-parity", "--rust-golden"])
            .expect("documented command parses");

        assert!(matches!(dev.task, Task::CheckParity { rust_golden: true }));
    }

    #[test]
    fn dispatches_each_command_with_its_cli_label() {
        let scratch = TempDir::new("main-dispatch");
        let missing_doc = scratch.join("missing-doc");
        let missing_site = scratch.join("missing-site");
        let (generated, noun) = run_task(Task::GenerateAll { mode: Mode::Check });
        assert_eq!(noun, "generated page(s)");
        if let Err(failures) = generated {
            assert!(
                !failures.is_empty(),
                "a failed generation check names its findings"
            );
        }

        let cases = [
            (
                Task::CheckParity { rust_golden: true },
                "Rust example(s)",
                true,
            ),
            (Task::RunExamples, "example(s)", true),
            (
                Task::CheckApiLinks {
                    doc_dir: Some(missing_doc),
                    site_dir: Some(missing_site),
                },
                "api-link target(s)",
                false,
            ),
            (Task::CheckGuideLinks, "guide citation(s)", true),
            (Task::CheckLints, "lint-mirror finding(s)", true),
        ];

        for (task, expected_noun, should_succeed) in cases {
            let (result, noun) = run_task(task);

            assert_eq!(noun, expected_noun);
            assert_eq!(
                result.is_ok(),
                should_succeed,
                "{expected_noun}: {result:?}"
            );
            if expected_noun == "api-link target(s)" {
                let failures = result.expect_err("missing output directories must fail");
                assert_eq!(failures.len(), 2);
                assert!(
                    failures
                        .iter()
                        .all(|error| error.to_string().contains("is not at"))
                );
            }
        }
    }
}
