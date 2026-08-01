//! `generate-all`: the list of generated pages, and the driver over it.
//!
//! Adding a page is one `GeneratedDoc` implementation plus one line in
//!
//! the only place that knows how many pages exist, so `--mode check` cannot
//! silently stop covering one.

use crate::error::Error;
use crate::generated_doc::{GeneratedDoc, Mode, Outcome, run_one};
use crate::generators;

/// Every generated page, in the order they are processed.
///
/// The generator handles the first three, it added `pystub`, and it added the five
/// after it. **All nine need nothing but the workspace.** the *Needs* column says
/// `api-links` needs a built wheel and therefore waits for `docs.yml`; measured at
/// it does not — the Python half of its map is the live module's own
/// symbol set, which `append_to_inittab!` delivers in-process exactly as it does
/// for `pystub`. So `--mode check` covers nine of nine in the fast
/// per-push gate.
///
/// `api-links` is processed last on purpose: it reads the same live module
/// `pystub` does, and running after it means a `--mode write` that has just
/// rewritten `atune.pyi` cannot leave the two describing different modules.
#[must_use]
pub fn generators() -> Vec<Box<dyn GeneratedDoc>> {
    vec![
        Box::new(generators::cli::CliReference),
        Box::new(generators::features::FeatureMatrix),
        Box::new(generators::errors::ErrorCatalog),
        Box::new(generators::pystub::PythonStub),
        Box::new(generators::catalog::Catalog),
        Box::new(generators::space_dsl::SpaceDsl),
        Box::new(generators::journal::JournalFormat),
        Box::new(generators::environment::Environment),
        Box::new(generators::api_links::ApiLinks),
    ]
}

/// Runs every generator under `mode`.
///
/// # Errors
///
/// Every failure, not just the first: a developer fixing drift wants the whole
/// list, and a gate that stops at the first difference makes the second one look
/// like a new regression.
pub fn run(mode: Mode) -> Result<(), Vec<Error>> {
    let mut failures: Vec<Error> = Vec::new();
    let mut updated = 0_usize;
    let generators = generators();

    for doc in &generators {
        match run_one(doc.as_ref(), mode) {
            Ok(Outcome::Unchanged) => {
                if mode == Mode::Write {
                    println!("unchanged  {}", doc.path());
                }
            }
            Ok(Outcome::Updated) => {
                updated += 1;
                println!("written    {}", doc.path());
            }
            Ok(Outcome::Printed) => {}
            Err(failure) => failures.push(failure),
        }
    }

    if !failures.is_empty() {
        return Err(failures);
    }
    match mode {
        Mode::Write => println!("{} of {} page(s) rewritten", updated, generators.len()),
        Mode::Check => println!("{} generated page(s) up to date", generators.len()),
        Mode::DryRun => {}
    }
    Ok(())
}
