#![forbid(unsafe_code)]
//! `atune_dev` — the repository's own developer tool, reached as `cargo dev`.
//!
//! It writes the generated reference pages and, in `--mode check`, fails when one
//! has drifted from the code it describes.
//! Drift is a red build, not a stale
//! page:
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

use clap::{Parser, Subcommand};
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
    /// Assert that paired examples agree bit-for-bit across the binding.
    ///
    /// Without a flag, both arms of every `examples/parity.toml` pair run and
    /// their `atune-parity/1` blocks are compared — which needs the Python wheel
    /// installed. With `--rust-golden`, only the Rust arms run and each is
    /// compared to its committed golden, which needs nothing but the workspace and
    /// therefore belongs in the fast per-push gate.
    ///
    /// # If it dies before printing anything
    ///
    /// `error while loading shared libraries: libpython3.NN.so.1.0` is the
    /// loader, not this command. `atune_dev` links `atune_python`, which embeds
    /// a real interpreter, so the binary needs `libpython` at *load* time —
    /// before `main` runs, which is why the message names neither a crate nor a
    /// task. A system interpreter usually leaves it somewhere the loader
    /// already looks; a `uv`- or `pyenv`-managed one does not. Fix by pointing
    /// the loader at that interpreter's own library directory:
    ///
    /// ```text
    /// LD_LIBRARY_PATH=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))') \
    ///     cargo dev check-parity
    /// ```
    ///
    /// Written down here because the failure is met while running *this*, and a
    /// bare loader error is exactly the kind of message somebody spends an hour
    /// on twice.
    CheckParity {
        /// Compare each Rust arm to its committed golden instead of to Python.
        #[arg(long)]
        rust_golden: bool,
    },
    /// Run every example under `examples/rust/`.
    ///
    /// Every one, not only the paired ones: running only the pairs would leave
    /// the unpaired examples compiled but never executed.
    RunExamples,
    /// Assert that every link in the API map resolves to a page that exists.
    ///
    /// `generate-all --mode check` proves the map matches the code. This proves
    /// the map matches the *published output*: every `rust:` path is a file in the
    /// rustdoc tree, every page in the facade's subtree of that tree is claimed by
    /// some key, and every `python:`/`cli:` anchor is an `id` on the page it
    /// names. It therefore needs both build artefacts, and belongs in `docs.yml`
    /// rather than the fast per-push gate.
    CheckApiLinks {
        /// The rustdoc tree. Defaults to `cargo metadata`'s target directory
        /// plus `/doc` — never a hardcoded `target/doc`, which is wrong whenever
        /// `CARGO_TARGET_DIR` is set.
        #[arg(long, value_name = "DIR")]
        doc_dir: Option<PathBuf>,
        /// The built site. Defaults to `site/`.
        #[arg(long, value_name = "DIR")]
        site_dir: Option<PathBuf>,
    },
    /// Assert that every citation of the guide names a page that exists.
    ///
    /// and the other half of `check-api-links`: that command resolves the
    /// links a *page* makes through `docs/api_links.yml`, this one resolves the
    /// links *prose* makes to the guide itself — a doc comment, a README, a
    /// runtime message. Three checks: no `blob/main` repository link survives
    /// outside the configured exclusion directory, every site-absolute citation names a real
    /// `docs/**.md`, and no generated page republishes a site-absolute URL where
    /// a page-relative one is verifiable. Needs no build artefact, so it belongs
    /// in the fast per-push gate.
    CheckGuideLinks,
    /// Assert that `atune_py`'s hand-copied lint table still mirrors the
    /// workspace's, and that its `unsafe` is still only the recorded operations.
    ///
    /// `atune_py` is the one crate that cannot write `[lints] workspace = true`
    /// — inheriting would re-impose `unsafe_code = "forbid"`, which its `PyO3`
    /// bridge cannot build under — so it copies the whole table with that single
    /// value relaxed to `deny`. Nothing else notices when the two drift, and the
    /// crate that would silently stop enforcing a lint is the only one in the
    /// workspace that writes `unsafe`.
    ///
    /// The second half bounds what the relaxation bought. `deny` is overridable
    /// from inside the crate by an `#[allow(unsafe_code)]` on any item, so the
    /// manifest permits `unsafe` without saying how much; the command parses the
    /// crate's sources and holds every hand-written `unsafe` to a written-down
    /// inventory. Reads two manifests and one small source tree, so it belongs
    /// in the fast per-push gate.
    CheckLints,
}

fn main() -> ExitCode {
    let dev = Dev::parse();
    let (result, noun) = match dev.task {
        Task::GenerateAll { mode } => (generate_all::run(mode), "generated page(s)"),
        Task::CheckParity { rust_golden } => (parity::check(rust_golden), "parity pair(s)"),
        Task::RunExamples => (parity::run_examples(), "example(s)"),
        Task::CheckApiLinks { doc_dir, site_dir } => (
            check_api_links::check(doc_dir, site_dir),
            "api-link target(s)",
        ),
        Task::CheckGuideLinks => (check_guide_links::run(), "guide citation(s)"),
        Task::CheckLints => (check_lints::run(), "lint-mirror finding(s)"),
    };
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
