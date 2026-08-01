//! The cross-language parity gate,
//! and the runner that keeps every example executed.
//!
//! # What this proves
//!
//! atune's determinism contract says the parameters of trial *n* are a pure
//! function of `(study seed, n, space)`. That promise crosses the binding
//! boundary too, because `atune_py` delegates to core's `optimize_with` and the
//! Python sampler factories ignore their `seed` argument in favour of the study
//! seed. So the strongest documentation gate available is: **the Rust
//! and Python versions of an example must agree on the answer** — and not
//! approximately, but bit for bit.
//!
//! No other HPO framework can run this gate, because none of them promises
//! bit-reproducibility across its bindings.
//!
//! # Why there are two halves
//!
//! `check-parity` runs both arms and compares them, which needs a built wheel.
//! `check-parity --rust-golden` compares only the Rust arm against a committed
//! golden, which needs nothing but the workspace — so it belongs in the fast
//! per-push gate, where a change in optimiser behaviour reddens CI immediately
//! rather than waiting for the documentation job.
//!
//! **The goldens are platform-pinned**, and each file says so. A parity block
//! carries float bits, and float bits from `cos` come from the platform libm,
//! which is not required to be correctly rounded and may differ between
//! platforms. Every `rust.yml` job is `ubuntu-latest` today
//! so one golden per arm is correct and cheap. If the release gate
//! ever gains a second OS, the choice is per-platform goldens or dropping the
//! value line — never a tolerance.

pub mod block;
pub mod manifest;

use std::path::Path;
use std::process::Command;

use crate::error::{Error, Result};
use crate::generated_doc::repo_root;
use block::{Block, Side};
use manifest::{Manifest, PYTHON_DIR, Pair};

/// Where the committed Rust-arm goldens live, relative to the repository root.
const GOLDEN_DIR: &str = "crates/atune_dev/goldens/parity";

/// The environment variable that rewrites the goldens.
///
/// Named to match the tree's existing `ATUNE_BENCH_BLESS` and
/// `ATUNE_BLESS_JOURNAL_GOLDEN` switches, so a reader who knows one knows this.
const BLESS: &str = "ATUNE_BLESS_PARITY";

/// Runs the parity gate.
///
/// With `rust_golden`, only the Rust arms run and each is compared to its
/// committed golden. Otherwise both arms run and are compared to each other.
///
/// # Errors
///
/// Every failure, collected rather than short-circuited: one run should report
/// every disagreeing pair, not just the first.
pub fn check(rust_golden: bool) -> core::result::Result<(), Vec<Error>> {
    let root = repo_root();
    let manifest = Manifest::load(root).map_err(|error| vec![error])?;
    let blessing = std::env::var_os(BLESS).is_some();

    // A gate with nothing to check is not a gate. An empty `[[pair]]` list — the
    // manifest emptied by a bad merge, or every pair moved to `unpaired` — printed
    // "0 pair(s) agree bit-for-bit" and exited 0, which reads in a CI log exactly
    // like the gate having run. This is the shape, and `check_api_links.rs`
    // was hardened against it while these two were not.
    if manifest.pairs.is_empty() {
        return Err(vec![Error::manifest(
            manifest::MANIFEST,
            "declares no `[[pair]]`, so the cross-language gate has nothing to compare and \
             would pass by having no work. The parity gate's whole claim is that the Rust and Python arms \
             agree bit for bit; a manifest with no pairs cannot make it."
                .to_owned(),
        )]);
    }

    let mut failures = Vec::new();
    let mut checked = 0_usize;
    for pair in &manifest.pairs {
        let outcome = if rust_golden {
            check_against_golden(root, pair, blessing)
        } else {
            check_across_languages(root, pair)
        };
        match outcome {
            Ok(()) => checked += 1,
            Err(error) => failures.push(error),
        }
    }

    if failures.is_empty() {
        let what = if rust_golden {
            "Rust arm(s) match their golden"
        } else {
            "pair(s) agree bit-for-bit"
        };
        println!("{checked} {what}");
        Ok(())
    } else {
        Err(failures)
    }
}

/// Runs both arms of one pair and compares their blocks.
fn check_across_languages(root: &Path, pair: &Pair) -> Result<()> {
    let rust = run_rust_arm(root, pair)?;
    let python = run_python_arm(root, pair)?;
    let left = Side {
        label: "the Rust arm".to_owned(),
        block: Block::parse(&rust, &rust_origin(pair))?,
    };
    let right = Side {
        label: "the Python arm".to_owned(),
        block: Block::parse(&python, &python_origin(pair))?,
    };
    let fields = left.block.len();
    block::compare(&pair.name, &left, &right, pair.compare)?;
    println!("{}: {fields} fields agree across the binding", pair.name);
    Ok(())
}

/// Compares one Rust arm against its committed golden.
fn check_against_golden(root: &Path, pair: &Pair, blessing: bool) -> Result<()> {
    let stdout = run_rust_arm(root, pair)?;
    let parsed = Block::parse(&stdout, &rust_origin(pair))?;
    let rendered = parsed.render();
    let relative = format!("{GOLDEN_DIR}/{}.txt", pair.name);
    let path = root.join(&relative);

    if blessing {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| Error::io(GOLDEN_DIR, source))?;
        }
        std::fs::write(&path, golden_text(pair, &rendered))
            .map_err(|source| Error::io(relative.clone(), source))?;
        println!("blessed {relative}");
        return Ok(());
    }

    let committed = std::fs::read_to_string(&path).map_err(|source| {
        Error::arm(
            rust_origin(pair),
            format!(
                "cannot read the golden {relative}: {source}. Create it deliberately with \
                 `{BLESS}=1 cargo dev check-parity --rust-golden`"
            ),
        )
    })?;
    let expected = strip_header_comments(&committed);
    if expected == rendered {
        return Ok(());
    }

    // Report through the same comparator, so a golden mismatch reads exactly
    // like a cross-language mismatch: first differing key, both values, bits.
    let left = Side {
        label: format!("the golden {relative}"),
        block: Block::parse(&expected, &relative)?,
    };
    let right = Side {
        label: "the Rust arm".to_owned(),
        block: parsed,
    };
    block::compare(&pair.name, &left, &right, pair.compare)
}

/// Renders a golden file: the pinning comment, then the block.
fn golden_text(pair: &Pair, rendered: &str) -> String {
    format!(
        "# Golden parity block for `{name}`, from the Rust arm.\n\
         #\n\
         # PLATFORM-PINNED, as a rule rather than a measurement per file. Any float\n\
         # field an example computes through a libm routine — `cos`, `ln`, `exp`,\n\
         # `sqrt` — carries the bits this machine's libm produced, and another\n\
         # platform's may differ; that would be a fact about the C library rather\n\
         # than about atune.\n\
         # Some examples touch no transcendental at all and their goldens are in\n\
         # fact portable, but which is which is not something this file can know,\n\
         # so every golden is treated as pinned. Every `rust.yml` job is\n\
         # `ubuntu-latest`, which is what makes one golden per arm correct here.\n\
         #\n\
         # The libm is named, not just the OS. `linux/x86_64` cannot distinguish the\n\
         # glibc a developer blessed on from the one `ubuntu-latest` runs, and glibc\n\
         # picks `__cos_fma`/`__exp_fma` by CPU ifunc, so two machines with the same\n\
         # version can still differ by a ULP. If this ever reddens on a float bit,\n\
         # this is the first line to inspect.\n\
         # Blessed on: {os}/{arch}, {libm}\n\
         # Regenerate deliberately: {BLESS}=1 cargo dev check-parity --rust-golden\n\
         {rendered}",
        name = pair.name,
        os = std::env::consts::OS,
        arch = std::env::consts::ARCH,
        libm = libm_identity(),
    )
}

/// The C library the float bits above came from, as far as it can be read cheaply.
///
/// Best effort by design: this is a *diagnostic* on a comment line, not an input to
/// any comparison, so an unknown answer is `unknown libm` rather than an error.
/// `ldd --version`'s first line names glibc's version on every glibc system and
/// musl's absence of one is itself informative.
fn libm_identity() -> String {
    Command::new("ldd")
        .arg("--version")
        .output()
        .ok()
        .and_then(|output| {
            String::from_utf8(output.stdout)
                .ok()
                .and_then(|text| text.lines().next().map(str::trim).map(str::to_owned))
        })
        .filter(|line| !line.is_empty())
        .unwrap_or_else(|| "unknown libm".to_owned())
}

/// Drops a golden's leading `#` comment lines.
fn strip_header_comments(text: &str) -> String {
    let body: Vec<&str> = text
        .lines()
        .skip_while(|line| line.starts_with('#'))
        .collect();
    let mut out = body.join("\n");
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

/// Runs every example under `examples/rust/`.
///
/// **Every** one, not only the `parity.toml` pairs: running only the paired ones
/// would leave the unpaired examples compiled but never executed, which is
/// exactly the state the tree's single example was in before execution.
///
/// The listing descends into subdirectories, and finding nothing is a failure —
/// see [`manifest::rust_sources`] and the empty check below.
///
/// # Errors
///
/// One entry per example that did not exit 0, collected. One entry, too, if the
/// directory holds no example at all.
pub fn run_examples() -> core::result::Result<(), Vec<Error>> {
    let root = repo_root();
    let mut names = match manifest::rust_sources(root) {
        Ok(found) => found
            .into_iter()
            .filter_map(|relative| relative.strip_suffix(".rs").map(str::to_owned))
            .collect::<Vec<_>>(),
        Err(error) => return Err(vec![error]),
    };
    names.sort();

    // The regression exists because the tree's single example was compiled and never run. A
    // runner that finds no example and reports "0 example(s) ran" at exit 0 puts it
    // straight back into that state while reading, in a CI log, as the gate having
    // held — the shape again.
    if names.is_empty() {
        return Err(vec![Error::io(
            manifest::RUST_DIR,
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "holds no `.rs` example, so the example gate would pass by having nothing to run. Every \
                 example is executed on every push precisely so that none of them is merely \
                 compiled.",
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

/// How a Rust arm's failure names itself.
fn rust_origin(pair: &Pair) -> String {
    format!("cargo run -p atune --example {}", pair.rust)
}

/// How a Python arm's failure names itself.
fn python_origin(pair: &Pair) -> String {
    format!("python {PYTHON_DIR}/{}", pair.python)
}

/// Runs a Rust arm and returns its stdout.
fn run_rust_arm(root: &Path, pair: &Pair) -> Result<String> {
    cargo_example(root, &pair.rust, &pair.args)
}

/// The facade's manifest, where an example declares the features it needs.
const FACADE_MANIFEST: &str = "crates/atune/Cargo.toml";

/// The features an example declares through `[[example]] required-features`.
///
/// says "examples needing a feature declare it with `required-features` in
/// `crates/atune/Cargo.toml`", and that mechanism only works if the runner passes
/// them: `cargo run --example <name>` on a gated example fails outright with
/// `target '<name>' in package 'atune' requires the features: '<feature>'`
/// Reading the manifest keeps the build light — the alternative,
/// `--all-features` for every example, drags `faer` and a bundled `SQLite` C
/// compile into a run that may need neither.
///
/// A manifest that cannot be read or parsed yields no features rather than an
/// error: the caller is about to run `cargo`, which will produce a far better
/// message than anything this function could invent.
fn required_features(root: &Path, example: &str) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(root.join(FACADE_MANIFEST)) else {
        return Vec::new();
    };
    let Ok(document) = text.parse::<toml_edit::DocumentMut>() else {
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
    let mut command = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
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

/// Runs a Python arm and returns its stdout.
fn run_python_arm(root: &Path, pair: &Pair) -> Result<String> {
    let origin = python_origin(pair);
    let mut command = Command::new(python_program());
    command
        .current_dir(root)
        .arg(format!("{PYTHON_DIR}/{}", pair.python));
    command.args(&pair.args);
    capture(command, &origin)
}

/// The Python interpreter to drive the Python arms with.
///
/// `PYTHON` first so a caller can point the gate at the interpreter that has the
/// wheel installed without activating anything.
fn python_program() -> std::ffi::OsString {
    std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into())
}

/// Runs a command, requiring exit 0 and returning its stdout.
fn capture(mut command: Command, origin: &str) -> Result<String> {
    let output = command
        .output()
        .map_err(|source| Error::arm(origin, format!("could not be started: {source}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(6).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        return Err(Error::arm(
            origin,
            format!(
                "exited with {}. Last stderr lines:\n{}",
                output.status,
                tail.join("\n")
            ),
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}
