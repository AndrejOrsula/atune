//! The cross-language parity gate, and the runner that keeps every
//! example executed.
//!
//! # What this proves
//!
//! atune's determinism contract says the parameters of trial *n* are a pure
//! function of `(study seed, n, space)`. That promise crosses the binding
//! boundary too, because `atune_py` delegates to core's `optimize_with` and the
//! Python sampler factories take no seed of their own (a non-`None` `seed=`
//! raises), so the study seed is the only one. So the strongest documentation
//! gate available is: **the Rust and Python versions of an example must agree
//! on the answer** — and not approximately, but bit for bit.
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
//! platforms. Every `rust.yml` job is `ubuntu-latest` today, so one golden per
//! arm is correct and cheap. If the release gate
//! ever gains a second OS, the choice is per-platform goldens or dropping the
//! value line — never a tolerance.

pub mod block;
mod golden;
pub mod manifest;
mod runner;

use std::path::Path;

use crate::error::{Error, Result};
use block::{Block, Side};
use manifest::{Manifest, Pair};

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
    let manifest = Manifest::load(root).map_err(|error| vec![error])?;
    let blessing = golden::blessing(
        env::var_os(golden::BLESS).as_deref(),
        env::var_os("CI").as_deref(),
    )
    .map_err(|error| vec![error])?;

    // A gate with nothing to check is not a gate. An empty `[[pair]]` list — the
    // manifest emptied by a bad merge, or every pair moved to `unpaired` — printed
    // "0 pair(s) agree bit-for-bit" and exited 0, which reads in a CI log exactly
    // like the gate having run. `check_api_links.rs` was hardened against that
    // shape while these two were not.
    if manifest.pairs.is_empty() {
        return Err(vec![Error::manifest(
            manifest::MANIFEST,
            "declares no `[[pair]]`, so the cross-language gate has nothing to compare and \
             would pass by having no work. The gate's whole claim is that the Rust and Python arms \
             agree bit for bit; a manifest with no pairs cannot make it."
                .to_owned(),
        )]);
    }

    let mut failures = Vec::new();
    let mut checked = 0_usize;
    for pair in &manifest.pairs {
        let outcome = if rust_golden {
            golden::check_against_golden(root, pair, blessing)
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
    let rust = runner::run_rust_arm(root, pair)?;
    let python = runner::run_python_arm(root, pair)?;
    let left = Side {
        label: "the Rust arm".to_owned(),
        block: Block::parse(&rust, &runner::rust_origin(pair))?,
    };
    let right = Side {
        label: "the Python arm".to_owned(),
        block: Block::parse(&python, &runner::python_origin(pair))?,
    };
    let fields = left.block.field_count();
    block::compare(&pair.name, &left, &right, pair.compare)?;
    println!("{}: {fields} fields agree across the binding", pair.name);
    Ok(())
}

use crate::generated_doc;
use core::result;
pub use runner::run_examples;
use std::env;
