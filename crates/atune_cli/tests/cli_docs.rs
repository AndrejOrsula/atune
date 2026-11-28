#![expect(
    clippy::panic,
    reason = "the documentation test reports unusable cases and environments by panicking"
)]
//! Runs every command in the CLI examples and checks its output.
//!
//! Each Markdown file in `examples/cli/` is a page of the user guide and a
//! [`trycmd`] case. In a `console` fence, `$ ` starts a command, `> ` continues
//! it, `? <status>` declares a non-zero exit status, and the remaining lines are
//! the expected output, where `[..]` and `...` match varying text. Other fences
//! and the prose are ignored.
//!
//! The test stages every case in a temporary directory. Each case starts in its
//! own sandbox holding a copy of the other files in `examples/cli/`, such as
//! `thermostat.sh`, so the study files the commands write never land in the
//! repository.
//!
//! When the CLI output changes on purpose, update the transcripts with
//!
//! ```console
//! $ TRYCMD=overwrite cargo test -p atune_cli --test cli_docs
//! ```
//!
//! and review the diff together with the prose around it.
//!
//! The commands run `thermostat.sh`, which needs a POSIX shell and `awk`.

use std::path::{Path, PathBuf};
use std::{env, fs, io};
use trycmd::TestCases;

/// The examples directory, relative to the package root that `cargo test` uses
/// as the working directory.
const CASES_DIR: &str = "../../examples/cli";

/// The `*.md` cases in [`CASES_DIR`], sorted, and the other files every case
/// starts with.
///
/// `trycmd` passes when it finds no case, so an empty or moved directory fails
/// here instead.
fn documented_cases() -> (Vec<PathBuf>, Vec<PathBuf>) {
    let entries =
        fs::read_dir(CASES_DIR).unwrap_or_else(|error| panic!("cannot read {CASES_DIR}: {error}"));
    let (mut cases, mut shared): (Vec<PathBuf>, Vec<PathBuf>) = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_file())
        .partition(|path| path.extension().is_some_and(|extension| extension == "md"));
    cases.sort();
    shared.sort();
    assert!(!cases.is_empty(), "no *.md case in {CASES_DIR}");
    (cases, shared)
}

/// Copies `case` into `staging` with a `<case>.in/` directory holding the
/// `shared` files and the empty `<case>.out/` directory that makes `trycmd` run
/// the case in a sandbox seeded from `<case>.in/`. Returns the staged case.
fn stage(case: &Path, shared: &[PathBuf], staging: &Path) -> io::Result<PathBuf> {
    let name = case
        .file_name()
        .unwrap_or_else(|| panic!("{} has no file name", case.display()));
    let staged = staging.join(name);
    fs::copy(case, &staged)?;
    let input = staged.with_extension("in");
    fs::create_dir(&input)?;
    for file in shared {
        if let Some(file_name) = file.file_name() {
            // `fs::copy` keeps the permissions, so scripts stay executable.
            fs::copy(file, input.join(file_name))?;
        }
    }
    fs::create_dir(staged.with_extension("out"))?;
    Ok(staged)
}

/// An inherited `ATUNE_TRIAL` would make the `ask`/`tell` example join a trial
/// that does not exist, and `trycmd` cannot remove a variable for one command.
fn refuse_a_leaking_environment() {
    if let Ok(value) = env::var("ATUNE_TRIAL") {
        panic!("ATUNE_TRIAL is set to {value:?}; unset it and run the test again");
    }
}

/// Runs every `console` block of every `examples/cli/*.md` against the `atune`
/// binary built by this package.
#[test]
fn cli_docs() -> io::Result<()> {
    refuse_a_leaking_environment();
    let staging = tempfile::tempdir()?;
    let (cases, shared) = documented_cases();
    let mut staged = Vec::new();
    for case in cases {
        staged.push((stage(&case, &shared, staging.path())?, case));
    }

    let suite = TestCases::new();
    for (copy, _) in &staged {
        suite.case(copy);
    }
    suite.run();

    if env::var_os("TRYCMD").is_some_and(|mode| mode == "overwrite") {
        for (copy, case) in &staged {
            fs::copy(copy, case)?;
        }
    }
    Ok(())
}
