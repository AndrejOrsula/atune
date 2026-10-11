//! `generate-all`: the list of generated pages, and the driver over it.
//!
//! Adding a page is one `GeneratedDoc` implementation plus one line in
//! [`generators()`]. The list is the only place that knows how many pages
//! exist, so `--mode check` cannot silently stop covering one.

use crate::error::Error;
use crate::generated_doc::{GeneratedDoc, Mode, Outcome, run_one};
use crate::generators;

/// Every generated page, in the order they are processed.
///
/// The first three are the original reference pages, the next four are the
/// Python stubs, and the five after them came later. **All twelve need nothing
/// but the workspace.** `api-links` was once recorded as needing a built wheel
/// and therefore waiting for `docs.yml`; measured, it does not — the Python half
/// of its map is the live module's own symbol set, which `append_to_inittab!`
/// delivers in-process exactly as it does for `pystub`. So `--mode check` covers
/// all twelve in the fast per-push gate.
///
/// `api-links` is processed last on purpose: it reads the same live module the
/// Python stubs do, and running after them means a `--mode write` cannot leave
/// the generated registries describing different modules.
#[must_use]
pub fn generators() -> Vec<Box<dyn GeneratedDoc>> {
    vec![
        Box::new(generators::cli::CliReference),
        Box::new(generators::features::FeatureMatrix),
        Box::new(generators::errors::ErrorCatalog),
        Box::new(generators::pystub::PythonStub::INIT),
        Box::new(generators::pystub::PythonStub::SAMPLERS),
        Box::new(generators::pystub::PythonStub::SCHEDULERS),
        Box::new(generators::pystub::PythonStub::PB2),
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

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "registry assertions use fixed in-memory values"
)]
mod tests {
    use super::generators;
    use std::collections::BTreeSet;

    #[test]
    fn generated_paths_are_unique_and_ordered() {
        let paths: Vec<&str> = generators()
            .iter()
            .map(|generator| generator.path())
            .collect();
        let unique: BTreeSet<&str> = paths.iter().copied().collect();

        assert_eq!(
            paths,
            vec![
                "docs/reference/cli.md",
                "docs/reference/features.md",
                "docs/reference/errors.md",
                "crates/atune_py/python/atune/__init__.pyi",
                "crates/atune_py/python/atune/samplers.pyi",
                "crates/atune_py/python/atune/schedulers.pyi",
                "crates/atune_py/python/atune/pb2.pyi",
                "docs/reference/catalog.md",
                "docs/reference/space-dsl.md",
                "docs/reference/journal-format.md",
                "docs/reference/environment.md",
                "docs/api_links.yml",
            ]
        );
        assert_eq!(paths.len(), unique.len());
    }
}
