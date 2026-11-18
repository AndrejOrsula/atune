#![expect(
    clippy::panic,
    reason = "an integration test refuses a hostile environment by panicking"
)]
//! The CLI documentation gate: every command in the CLI documentation
//! runs, and prints what the documentation says it prints.
//!
//! The cases are the Markdown files in `examples/cli/`, and they are not test
//! fixtures with sentences attached — they *are* the CLI how-to prose. Each one
//! is included verbatim into a page under `docs/howto/` (`--8<--`, through
//! `pymdownx.snippets`), so a reader on the site and this test read the same
//! bytes. One artefact, three jobs: prose, example, test.
//!
//! [`trycmd`] enumerates the `console` fences of each file. A `$ ` line starts a
//! command (`> ` continues it), an optional `? <status>` line declares a non-zero
//! exit, and everything after it — stdout and stderr interleaved — is the
//! expected transcript, matched with `[..]`/`...` elision. Blocks in any other
//! language, and prose outside a fence, are ignored, which is why the pages can
//! also show the program being tuned.
//!
//! # When the CLI legitimately changes
//!
//! ```console
//! $ TRYCMD=overwrite cargo test -p atune_cli --test cli_docs
//! ```
//!
//! rewrites the expected transcripts in place, elision markers preserved on a
//! best-effort basis. Read the resulting diff: it is a documentation change, and
//! the prose around it may need to change with it.
//!
//! # Why every case needs an `.out/` directory
//!
//! `<case>.in/` is the working directory a case starts from: `trycmd` makes it
//! the cwd of every command in `<case>.md`, which is how `./thermostat.sh` and
//! `thermostat.atj` can be written as the short, copy-pasteable paths a reader
//! would actually type. Two of the three cases have one — a shell script to tune,
//! and a finished study to inspect.
//!
//! `<case>.out/` is what makes that working directory a *copy*, and it is
//! required whether or not there is an `.in/`. Measured on `trycmd` 1.2.1
//! (`schema.rs`: `sandbox = path.with_extension("out").exists()`): a Markdown
//! case has no `.toml` in which to set `fs.sandbox`, so without `.out/` an `.in/`
//! is used **in place** and a case with no `.in/` runs in the *crate* directory.
//! Either way the study files, session pointers and HTML reports the cases write
//! would land in the repository. That is not merely a dirty tree — `atune run`
//! *resumes* a study that already exists, so a case whose journal survived the
//! previous run prints `(resumed)` and the suite passes exactly once. With
//! `.out/` present, each case gets a throwaway temporary directory seeded from
//! `.in/`, and the committed copy is never written to.
//!
//! The `.out/` directories therefore hold nothing but a `.keep`: at teardown
//! `trycmd` compares only the files that are actually *in* `.out/` against the
//! sandbox (`snapbox::dir::PathDiff::subset_matches_iter`) and skips `.keep`, so
//! an empty one buys the sandbox and asserts nothing about it. Committing an
//! expected `thermostat.atj` or `report.html` there would assert something real,
//! and is deliberately not done: a journal carries creation timestamps, and a
//! byte-exact HTML golden belongs to the report's own tests rather than to a
//! documentation page.
//!
//! `inspect_a_study.in/thermostat.atj` is a committed fixture, and reproducible
//! rather than mysterious: it is what the first command of
//! `examples/cli/tune_a_script.md` wrote under the earlier, univariate TPE
//! default (the page says so). Regenerate it by running that command in a
//! scratch directory and copying the journal over, then revise the page's prose
//! about the trial table — `TRYCMD=overwrite` rewrites expected *output*, never
//! a case's input files.
use std::path::PathBuf;
use std::{env, fs};
use trycmd::TestCases;

/// The documentation directory, relative to this package's root — which is the
/// working directory `cargo test` gives an integration test.
const CASES_DIR: &str = "../../examples/cli";

/// Every `*.md` in [`CASES_DIR`], sorted, with the two invariants that make the
/// suite trustworthy asserted first.
///
/// Neither is decoration. `trycmd` reacts to a glob that matches nothing by
/// printing `There are no trycmd tests enabled yet` on stderr and **passing**
/// (`runner.rs`: `if self.cases.is_empty()`), so a moved or renamed directory
/// would turn this test into a gate that cannot go red — exactly the
/// vacuous-pass failure mode. And a case without its `.out/` sibling runs in
/// the repository instead of in a sandbox (see above), which is a silent
/// one-shot pass rather than a visible failure. Both are cheap to check and impossible to notice.
fn documented_cases() -> Vec<PathBuf> {
    let entries = fs::read_dir(CASES_DIR).unwrap_or_else(|error| {
        panic!(
            "cannot read {CASES_DIR}: {error}. The CLI documentation cases live \
             there and this test is the gate that runs them; if they moved, this \
             file and gate 12 in `docs/project/contributing.md` move with \
             them."
        )
    });
    let mut cases: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|extension| extension == "md"))
        .collect();
    cases.sort();

    assert!(
        !cases.is_empty(),
        "no *.md case in {CASES_DIR}: trycmd would print a warning and pass, so \
         this asserts instead"
    );
    for case in &cases {
        let sandbox = case.with_extension("out");
        assert!(
            sandbox.is_dir(),
            "{} has no {} directory, so trycmd would run it in the repository \
             rather than in a copy: create the directory with an empty `.keep` \
             file in it",
            case.display(),
            sandbox.display()
        );
    }
    cases
}

/// `ATUNE_TRIAL` in the ambient environment would turn the standalone pointer
/// case into an intentionally incomplete owner handoff.
/// `trycmd`'s per-step `VAR=value` syntax can add a variable but not remove one,
/// and the harness-level [`TestCases::env`](trycmd::TestCases::env) would
/// override the one step that sets it on purpose — so the leak is refused here,
/// with the reason, rather than surfacing as a confusing diff.
fn refuse_a_leaking_environment() {
    if let Ok(value) = env::var("ATUNE_TRIAL") {
        panic!(
            "ATUNE_TRIAL is set to {value:?} in this shell. Without its worker, \
             epoch, study, and sampler fields this is an incomplete scripted \
             handoff, so it would invalidate examples/cli/ask_tell_handshake.md. \
             Unset it and re-run."
        );
    }
}

/// The gate. Every `console` block of every `examples/cli/*.md`, run and compared.
///
/// `atune` resolves to the binary this package builds, through `trycmd`'s
/// cargo-bin lookup, so the documentation is tested against the CLI in the tree
/// rather than against whatever is on `PATH`. Anything else a case names — `awk`,
/// or the `/bin/sh` shebang of `tune_a_script.in/thermostat.sh` — is a child of
/// `atune run`, not of `trycmd`, and needs a POSIX environment: on Windows the
/// tuning case would fail on the script rather than on atune. The gate runs on
/// Linux.
#[test]
fn cli_docs() {
    refuse_a_leaking_environment();
    let cases = documented_cases();
    let suite = TestCases::new();
    for case in cases {
        suite.case(case);
    }
}
