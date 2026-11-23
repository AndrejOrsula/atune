//! `generate-all`: the list of generated pages, and the driver over it.
//!
//! Adding a page is one `GeneratedDoc` implementation plus one line in
//! [`generators()`]. The list is the only place that knows how many pages
//! exist, so `--mode check` cannot silently stop covering one.

use crate::error::Error;
use crate::generated_doc::{GeneratedDoc, Mode, Outcome};
use crate::{generated_doc, generators};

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
        record_outcome(doc.as_ref(), mode, &mut updated, &mut failures);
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

fn record_outcome(
    doc: &dyn GeneratedDoc,
    mode: Mode,
    updated: &mut usize,
    failures: &mut Vec<Error>,
) {
    match generated_doc::run_one(doc, mode) {
        Ok(Outcome::Unchanged) => {
            if mode == Mode::Write {
                println!("unchanged  {}", doc.path());
            }
        }
        Ok(Outcome::Updated) => {
            *updated += 1;
            println!("written    {}", doc.path());
        }
        Ok(Outcome::Printed) => {}
        Err(failure) => failures.push(failure),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::{env, fs, process, thread};

    use crate::error::Result;
    use crate::generated_doc::{Framing, GeneratedDoc};

    struct WholeFile {
        path: &'static str,
        content: &'static str,
    }

    impl GeneratedDoc for WholeFile {
        fn path(&self) -> &'static str {
            self.path
        }

        fn label(&self) -> &'static str {
            "generate-all-test"
        }

        fn framing(&self) -> Framing {
            Framing::WholeFile
        }

        fn render(&self) -> Result<String> {
            Ok(self.content.to_owned())
        }
    }

    #[test]
    fn generated_paths_are_unique_and_ordered() {
        let paths: Vec<&str> = super::generators()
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

    #[test]
    fn record_outcome_tracks_updates_unchanged_pages_prints_and_failures() {
        use crate::error::Error;
        use crate::generated_doc::Mode;

        let path = env::temp_dir().join(format!(
            "atune-generate-all-{}-{}.txt",
            process::id(),
            thread::current().name().unwrap_or("test")
        ));
        let doc = WholeFile {
            path: Box::leak(path.to_string_lossy().into_owned().into_boxed_str()),
            content: "known generated content",
        };
        let mut updated = 0;
        let mut failures = Vec::new();

        super::record_outcome(&doc, Mode::Write, &mut updated, &mut failures);
        assert_eq!(updated, 1);
        assert!(failures.is_empty());
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "known generated content\n"
        );

        super::record_outcome(&doc, Mode::Write, &mut updated, &mut failures);
        assert_eq!(updated, 1, "an unchanged page is not counted as rewritten");
        assert!(failures.is_empty());

        super::record_outcome(&doc, Mode::DryRun, &mut updated, &mut failures);
        assert_eq!(updated, 1);
        assert!(failures.is_empty());
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "known generated content\n"
        );

        let drift = WholeFile {
            path: doc.path,
            content: "different generated content",
        };
        super::record_outcome(&drift, Mode::Check, &mut updated, &mut failures);
        assert_eq!(updated, 1);
        assert!(matches!(
            failures.as_slice(),
            [Error::Drift { line: 1, .. }]
        ));

        fs::remove_file(path).unwrap();
    }
}
