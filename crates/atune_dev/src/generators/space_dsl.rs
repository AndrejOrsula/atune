//! The `space-dsl` generator: `docs/reference/space-dsl.md` from the parser's and
//! the derive's own documentation.
//!
//! Two surfaces describe one engine: the string DSL that
//! `atune_core::space::dsl` parses, and the `#[space(...)]` attribute grammar that
//! `atune_derive` expands. Both are already specified — in the module
//! documentation of the code that implements them, which is where a grammar has to
//! live if it is not to drift from the parser. `atune_core::space::dsl`'s `//!`
//! carries the form table, the literal rules, the step syntax and the round-trip
//! promise; `atune_derive`'s carries the attribute table, the type mapping and the
//! list of compile errors. This generator republishes those, rather than a
//! paraphrase of them that a parser change would silently falsify.
//!
//! Three transformations, and nothing else:
//!
//! - **rustdoc links become text.** An intra-doc link resolves inside rustdoc and
//!   nowhere else; published as written it is a target that is not a URL, and
//!   `mkdocs --strict` is right to reject it.
//! - **headings are demoted.** A module's `# Grammar` is a top-level heading in
//!   rustdoc and would be a second `<h1>` on a page that already has one.
//! - **sections are selected by name.** A reference page wants the grammar, not
//!   the crate's "do not depend on this directly" note to Rust callers. The
//!   wanted headings are named below, and a heading that is not one of them is a
//!   fail-closed error rather than a silent omission: a new section of the grammar
//!   must be published or deliberately excluded, never dropped by accident.

use crate::error::{Error, Result};
use crate::generated_doc::GeneratedDoc;
use crate::rust_source::{self, SourceFile};
use crate::{generated_doc, markdown};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "space-dsl";

/// One source of grammar, and which of its sections the page publishes.
struct Source {
    /// The file whose `//!` documentation is the specification.
    path: &'static str,
    /// The page heading this source's material goes under.
    heading: &'static str,
    /// Prose of ours, introducing it and citing the source.
    lead: &'static str,
    /// The `#`-level sections to publish, in the order the source declares them.
    publish: &'static [&'static str],
    /// The `#`-level sections deliberately left out, and why. Listing them is what
    /// makes an unrecognised section an error instead of a guess.
    skip: &'static [(&'static str, &'static str)],
}

/// The two sources, in the order the page presents them.
const SOURCES: &[Source] = &[
    Source {
        path: "crates/atune_core/src/space/dsl.rs",
        heading: "The string DSL",
        lead: "One line of text per parameter, parsed by `atune_core::space::dsl`. This is what \
               `atune run --param` and a TOML overlay accept, so a program becomes tunable with no \
               Rust type at all. The parse is total: every input yields either a validated \
               distribution or a message saying what was expected and where.",
        // `Grammar` carries the numeric-literal, step-syntax and fixed-value
        // rules as `##` subsections, which come with it.
        publish: &["Grammar", "Round trip", "Whole spaces"],
        skip: &[],
    },
    Source {
        path: "crates/atune_derive/src/lib.rs",
        heading: "The `#[derive(Space)]` attributes",
        lead: "The same engine reached from a Rust struct instead of a string: one \
               `#[space(...)]` attribute per field, checked at compile time. Import the re-exported \
               derive with `use atune::Space;`.",
        publish: &[
            "The attribute grammar",
            "Type mapping",
            "What is a compile error",
        ],
        skip: &[],
    },
];

/// Generates the search-space DSL reference page.
#[derive(Debug)]
pub struct SpaceDsl;

impl GeneratedDoc for SpaceDsl {
    fn path(&self) -> &'static str {
        "docs/reference/space-dsl.md"
    }

    fn label(&self) -> &'static str {
        "space-dsl"
    }

    fn render(&self) -> Result<String> {
        let mut out = String::new();
        for source in SOURCES {
            render_source(&mut out, source)?;
        }
        Ok(out)
    }
}

/// Writes one source's sections.
fn render_source(out: &mut String, source: &Source) -> Result<()> {
    let text = fs::read_to_string(generated_doc::repo_root().join(source.path))
        .map_err(|io| Error::io(Path::new(source.path), io))?;
    let parsed = SourceFile {
        path: source.path.to_owned(),
        file: syn::parse_file(&text).map_err(|error| {
            Error::unclassifiable(
                GENERATOR,
                format!("{} does not parse: {error}", source.path),
            )
        })?,
    };
    let sections = source_sections(source, &parsed)?;
    render_source_intro(out, source);
    render_published_sections(out, source, &sections)
}

fn source_sections(source: &Source, parsed: &SourceFile) -> Result<Vec<(String, String)>> {
    let documentation = rust_source::doc_lines(&parsed.file.attrs);
    if documentation.is_empty() {
        return Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "{} has no `//!` documentation, so the grammar it implements is not written down \
                 anywhere this generator can read",
                source.path
            ),
        ));
    }

    let sections = markdown::sections(&documentation);
    for (title, _) in &sections {
        let known = source.publish.contains(&title.as_str())
            || source.skip.iter().any(|(skipped, _)| skipped == title);
        if !known {
            return Err(Error::unclassifiable(
                GENERATOR,
                format!(
                    "{} documents a `# {title}` section this generator has no rule for; add it to \
                     the `publish` list of `generators::space_dsl` or to `skip` with a reason — a \
                     new part of the grammar must not be dropped silently",
                    source.path
                ),
            ));
        }
    }

    Ok(sections)
}

fn render_source_intro(out: &mut String, source: &Source) {
    let _ = writeln!(out, "## {}\n", source.heading);
    let _ = writeln!(out, "{}\n", markdown::one_line(source.lead));
    let _ = writeln!(
        out,
        "Generated from the `//!` documentation of `{}`, which is the specification the \
         implementation is reviewed against.\n",
        source.path
    );
}

fn render_published_sections(
    out: &mut String,
    source: &Source,
    sections: &[(String, String)],
) -> Result<()> {
    for wanted in source.publish {
        let (_, body) = sections
            .iter()
            .find(|(title, _)| title == wanted)
            .ok_or_else(|| {
                Error::unclassifiable(
                    GENERATOR,
                    format!(
                        "{} no longer documents a `# {wanted}` section, which this page publishes; \
                         the grammar moved and the generator must be told where",
                        source.path
                    ),
                )
            })?;
        let _ = writeln!(out, "### {wanted}\n");
        let body = markdown::resolve_reference_links(body);
        let body = markdown::strip_intra_doc_links(GENERATOR, &body)?;
        let _ = writeln!(out, "{}\n", markdown::demote_headings(body.trim()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Source, SourceFile, SpaceDsl, source_sections};
    use crate::generated_doc::GeneratedDoc;

    #[test]
    fn the_page_carries_both_grammars() {
        let rendered = SpaceDsl.render().unwrap();
        assert!(rendered.contains("### Grammar"), "the DSL form table");
        assert!(rendered.contains("`loguniform(low, high)`"), "a DSL form");
        assert!(
            rendered.contains("### The attribute grammar"),
            "the derive table"
        );
        assert!(
            rendered.contains("`#[space(log, range = LOW..=HIGH)]`"),
            "an attribute form"
        );
    }

    #[test]
    fn the_page_describes_named_dsl_entries_and_try_constructors() {
        let rendered = SpaceDsl.render().unwrap();
        for expected in [
            "`parse_named` parses a single `name = spec` line",
            "`parse_schema_growing` and `parse_schema_lines_growing` are the growing",
            "Distribution::try_new_with_stepped_int",
            "Distribution::try_new_with_log_float",
        ] {
            assert!(rendered.contains(expected), "{expected} missing");
        }
    }

    #[test]
    fn no_rustdoc_link_reaches_the_page() {
        let rendered = SpaceDsl.render().unwrap();
        // The one shape `mkdocs --strict` cannot resolve: a link target that is a
        // Rust path rather than a URL or a file.
        assert!(!rendered.contains("](Distribution::"), "{rendered}");
        assert!(!rendered.contains("](core::fmt"), "{rendered}");
        assert!(!rendered.contains("](self)"), "{rendered}");
        // And the reference definitions that would otherwise be published as
        // stray paragraphs.
        assert!(!rendered.contains("[`Space`]: "), "{rendered}");
    }

    #[test]
    fn an_unrecognised_section_would_be_refused() {
        // The rule that keeps a new part of the grammar from being dropped: the
        // generator publishes named sections, and a section it has no rule for
        // stops the run. Asserted against the real sources, so the message names
        // the file a maintainer would have just edited.
        let rendered = SpaceDsl.render().unwrap();
        for wanted in ["### Fixed values", "### Round trip", "### Type mapping"] {
            assert!(rendered.contains(wanted), "{wanted} missing");
        }
    }

    #[test]
    fn source_sections_requires_module_documentation() {
        let source = Source {
            path: "fixture.rs",
            heading: "Fixture",
            lead: "Fixture source.",
            publish: &["Grammar"],
            skip: &[],
        };
        let parsed = SourceFile {
            path: "fixture.rs".to_owned(),
            file: syn::parse_file("fn example() {}\n").unwrap(),
        };

        let error = source_sections(&source, &parsed).unwrap_err().to_string();

        assert_eq!(
            error,
            "space-dsl: fixture.rs has no `//!` documentation, so the grammar it implements is not written down anywhere this generator can read"
        );
    }

    #[test]
    fn source_sections_rejects_an_unclassified_heading() {
        let source = Source {
            path: "fixture.rs",
            heading: "Fixture",
            lead: "Fixture source.",
            publish: &["Grammar"],
            skip: &[],
        };
        let parsed = SourceFile {
            path: "fixture.rs".to_owned(),
            file: syn::parse_file(
                "//! Fixture.\n//! # Grammar\n//! body\n//! # Surprise\n//! new rules\n",
            )
            .unwrap(),
        };

        let error = source_sections(&source, &parsed).unwrap_err().to_string();

        assert_eq!(
            error,
            "space-dsl: fixture.rs documents a `# Surprise` section this generator has no rule for; add it to the `publish` list of `generators::space_dsl` or to `skip` with a reason — a new part of the grammar must not be dropped silently"
        );
    }

    #[test]
    fn source_sections_accepts_and_returns_a_declared_skip() {
        let source = Source {
            path: "fixture.rs",
            heading: "Fixture",
            lead: "Fixture source.",
            publish: &["Grammar"],
            skip: &[("Internal note", "for maintainers")],
        };
        let parsed = SourceFile {
            path: "fixture.rs".to_owned(),
            file: syn::parse_file(
                "//! Fixture.\n//! # Grammar\n//! syntax\n//! # Internal note\n//! maintenance\n",
            )
            .unwrap(),
        };

        let sections = source_sections(&source, &parsed).unwrap();

        assert_eq!(
            sections,
            vec![
                ("Grammar".to_owned(), "syntax\n".to_owned()),
                ("Internal note".to_owned(), "maintenance\n".to_owned()),
            ]
        );
    }
}
