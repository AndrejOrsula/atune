//! The `GeneratedDoc` contract, and the pragma splice that enforces it.
//!
//! A generated page is a hand-written page with a hole in it. The hole is
//! delimited by two HTML comments —
//!
//! ```text
//! <!-- Begin auto-generated <label> -->
//! <!-- End auto-generated <label> -->
//! ```
//!
//! — and this module is the only code that touches what lies between them.
//! Everything outside is the author's: introduction, caveats, cross-links. The
//! four requirements of a generated page are all
//! enforced here rather than left to each generator:
//!
//! - **idempotent** — the splice is a pure function of (framing, rendered
//!   content), so writing twice writes the same bytes;
//! - **deterministic** — nothing in this module reads a clock, an environment
//!   variable or a hash map, and the only absolute path it forms is the one used
//!   to open a file, never one it emits;
//! - **fail-closed** — a missing page, a missing pragma, a doubled pragma and a
//!   generator that returns `Err` all stop the run in every mode;
//! - **framing-preserving** — the expected bytes are built by *copying* the
//!   framing from disk, so `--mode check` cannot fail on prose and `--mode
//!   write` cannot destroy it.

use crate::error::{Error, Result};
use std::path::Path;

/// The repository root.
///
/// Resolved from this crate's manifest directory at compile time, so `cargo dev`
/// behaves the same from any working directory. It is used to *open* files and
/// is never rendered into a page — a generated page contains repository-relative
/// paths only.
#[must_use]
pub fn repo_root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

/// How a generator's output relates to the file that holds it.
///
/// The pragma form assumes the
/// output is Markdown, because the pragmas *are* HTML comments. `pystub`
/// broke that assumption: its three outputs under
/// `crates/atune_py/python/atune/` are Python stubs, and a Python stub has no
/// HTML comment to hide a pragma in. This enum is the whole accommodation —
/// one method on the trait with a default, so the seven Markdown generators are
/// untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Framing {
    /// The default. The output is spliced between
    /// `<!-- Begin auto-generated {label} -->` and `<!-- End … -->`, and every
    /// byte outside the pragmas is the author's.
    Pragmas,
    /// The generator owns the file entirely: `--mode write` writes it (creating
    /// it if absent) and `--mode check` compares **every byte**, trailing
    /// newline included. There is no framing to preserve — which is the point:
    /// framing-preservation exists so hand-written prose survives, and a file
    /// with no hand-written prose has nothing to survive. The generated file
    /// says so in its own first line, in its own comment syntax; that banner is
    /// this mode's pragma.
    WholeFile,
}

/// One generated documentation region.
///
/// Adding a generator is this trait plus one line in
/// [`generate_all::generators`](crate::generate_all::generators).
pub trait GeneratedDoc {
    /// Where the output lives, relative to the repository root.
    fn path(&self) -> &'static str;

    /// The pragma label. Output is written between
    /// `<!-- Begin auto-generated {label} -->` and `<!-- End … -->`.
    ///
    /// Under [`Framing::WholeFile`] no pragma is written, and the label is used
    /// only in diagnostics.
    fn label(&self) -> &'static str;

    /// Whether the output is spliced into a hand-written page or *is* the file.
    ///
    /// Defaults to [`Framing::Pragmas`].
    fn framing(&self) -> Framing {
        Framing::Pragmas
    }

    /// The content between the pragmas.
    ///
    /// # Errors
    ///
    /// Whatever the generator cannot determine from the code it reads. Errors
    /// are fatal in every mode: a generator that cannot determine the truth
    /// must not emit a guess.
    fn render(&self) -> Result<String>;
}

/// What `generate-all` does to the pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    /// Rewrite each page's generated region in place.
    Write,
    /// Compare each page against what would be written, and fail on any
    /// difference. This is the gate.
    Check,
    /// Print what each generator produces, touching nothing.
    DryRun,
}

/// What one generator did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The page on disk already matched (`Write` and `Check`).
    Unchanged,
    /// The page was rewritten (`Write` only).
    Updated,
    /// The content went to standard output (`DryRun` only).
    Printed,
}

/// The opening pragma for `label`.
fn begin_pragma(label: &str) -> String {
    format!("<!-- Begin auto-generated {label} -->")
}

/// The closing pragma for `label`.
fn end_pragma(label: &str) -> String {
    format!("<!-- End auto-generated {label} -->")
}

/// Runs one generator under `mode`.
///
/// # Errors
///
/// [`Error::Unclassifiable`] if the generator cannot read its source of truth,
/// [`Error::Io`] if the page cannot be read or written, [`Error::Pragma`] if the
/// page's pragmas are missing or duplicated, and [`Error::Drift`] under
/// [`Mode::Check`] if the page does not match.
pub fn run_one(doc: &dyn GeneratedDoc, mode: Mode) -> Result<Outcome> {
    let content = site_links_page_relative(doc)?;
    guard_no_pragma(doc, &content)?;

    if mode == Mode::DryRun {
        println!("===== {} — {} =====", doc.path(), doc.label());
        println!("{}", content.trim_end_matches('\n'));
        return Ok(Outcome::Printed);
    }

    let absolute = repo_root().join(doc.path());
    let existing = match std::fs::read_to_string(&absolute) {
        Ok(existing) => existing,
        // A whole-file output may legitimately not exist yet — the first
        // `--mode write` creates it. Under `--mode check` the empty string then
        // drifts at line 1, which reports the missing file with the same
        // "run --mode write" hint as any other drift. A pragma page must
        // already exist: its framing is hand-written and no generator can
        // invent it.
        Err(source)
            if source.kind() == std::io::ErrorKind::NotFound
                && doc.framing() == Framing::WholeFile =>
        {
            String::new()
        }
        Err(source) => return Err(Error::io(doc.path(), source)),
    };
    let expected = match doc.framing() {
        Framing::Pragmas => normalise_final_newline(&splice(doc, &existing, &content)?),
        Framing::WholeFile => whole_file(&content),
    };

    if expected == existing {
        return Ok(Outcome::Unchanged);
    }
    match mode {
        Mode::Write => {
            std::fs::write(&absolute, &expected).map_err(|source| Error::io(doc.path(), source))?;
            Ok(Outcome::Updated)
        }
        Mode::Check => Err(drift(doc, &expected, &existing)),
        // Dry-run prints and returns before any of this, so the mode cannot
        // still be `DryRun` here. Recorded rather than folded into another arm:
        // writing a file or reporting drift are both wrong for a mode whose
        // whole contract is that it touches nothing, so the branch has no
        // correct behaviour to fall back to.
        #[expect(
            clippy::unreachable,
            reason = "the dry-run mode returns above, before anything can be written"
        )]
        Mode::DryRun => unreachable!("dry-run returned above"),
    }
}

/// Renders one generator's output, with this site's own absolute URLs made
/// page-relative.
///
/// Applied here rather than in each generator, for the reason
/// [`markdown::site_links_page_relative`](crate::markdown::site_links_page_relative)
/// exists at all: the rule is a property of the *page being written*, and every
/// generator that inlines doc-comment or clap prose is subject to it — `catalog`,
/// `cli`, `errors`, `environment`, `journal` and `space-dsl` all carry such a
/// citation today. One call site cannot be forgotten by the tenth generator; six
/// can. It also means the rule holds for `--mode dry-run`, so the printed output is
/// the bytes that would be written.
///
/// A [`Framing::WholeFile`] output outside `docs/` is exempt, and the three
/// Python stubs under `crates/atune_py/python/atune/` are read by tooling with
/// no notion of a page, so their citations stay absolute. `docs/api_links.yml`
/// is under `docs/` but is not a page and spells no site URL — it carries the
/// *templates* the resolver applies.
fn site_links_page_relative(doc: &dyn GeneratedDoc) -> Result<String> {
    let content = doc.render()?;
    let path = doc.path();
    if doc.framing() == Framing::WholeFile && !crate::markdown::is_markdown(path) {
        return Ok(content);
    }
    crate::markdown::site_links_page_relative(doc.label(), path, &content)
}

/// Rejects rendered content that carries a pragma of its own.
///
/// Without this a generator could nest or close its own region, and the next
/// run would splice into the wrong place — a corruption that `--mode check`
/// would then report forever.
fn guard_no_pragma(doc: &dyn GeneratedDoc, content: &str) -> Result<()> {
    if content.contains("<!-- Begin auto-generated") || content.contains("<!-- End auto-generated")
    {
        return Err(Error::unclassifiable(
            "generated_doc",
            format!(
                "the content rendered for `{}` contains an auto-generated pragma; \
                 generated content may not delimit its own region",
                doc.path()
            ),
        ));
    }
    Ok(())
}

/// Builds the bytes a [`Framing::WholeFile`] output should hold.
///
/// Exactly one trailing newline, whatever the generator produced, so that two
/// consecutive `--mode write` runs agree and `--mode check` can be a comparison
/// of every byte.
fn whole_file(content: &str) -> String {
    format!("{}\n", content.trim_end_matches('\n'))
}

/// Ends a page with exactly one newline.
///
/// This is the one byte of a pragma page that framing-preservation does *not*
/// leave to the author, and closing it was part of the cleanup
///
/// [`splice`] copies the framing — the final newline included — from the file on
/// disk, so a page whose last byte had been stripped produced expected bytes that
/// were also missing it, and `--mode check` compared them equal. `check` and
/// `write` agreed, so nothing was ever *inconsistent*; a byte of formatting was
/// simply unenforced, and a text file without its final newline is the kind of
/// thing every diff tool complains about and no gate noticed. Normalising here
/// means `write` fixes it and `check` reports it as drift on the last line.
fn normalise_final_newline(page: &str) -> String {
    format!("{}\n", page.trim_end_matches('\n'))
}

/// Builds the bytes the page should hold: its own framing, with `content`
/// between the pragmas.
fn splice(doc: &dyn GeneratedDoc, existing: &str, content: &str) -> Result<String> {
    let begin = begin_pragma(doc.label());
    let end = end_pragma(doc.label());
    let begin_at = sole_line(doc, existing, &begin)?;
    let end_at = sole_line(doc, existing, &end)?;

    if end_at < begin_at {
        return Err(pragma_error(
            doc,
            format!(
                "the `End auto-generated {}` pragma comes before the `Begin` one",
                doc.label()
            ),
        ));
    }

    let after_begin = begin_at + begin.len();
    let mut spliced = String::with_capacity(existing.len() + content.len());
    spliced.push_str(&existing[..after_begin]);
    spliced.push('\n');
    let body = content.trim_matches('\n');
    if !body.is_empty() {
        // A blank line on each side of the body, which is how ruff's generated
        // pages are shaped and what Python-Markdown needs: an HTML
        // comment starts a raw-HTML block that runs to the next blank line, so a
        // heading on the line straight after the pragma would be swallowed whole
        // instead of rendered.
        spliced.push('\n');
        spliced.push_str(body);
        spliced.push_str("\n\n");
    }
    spliced.push_str(&existing[end_at..]);
    Ok(spliced)
}

/// Locates `marker`, requiring it to appear exactly once and alone on its line.
fn sole_line(doc: &dyn GeneratedDoc, existing: &str, marker: &str) -> Result<usize> {
    let mut found = existing.match_indices(marker);
    let Some((at, _)) = found.next() else {
        return Err(pragma_error(doc, format!("`{marker}` is missing")));
    };
    if found.next().is_some() {
        return Err(pragma_error(
            doc,
            format!("`{marker}` appears more than once"),
        ));
    }
    let starts_line = at == 0 || existing.as_bytes()[at - 1] == b'\n';
    let ends_line = existing[at + marker.len()..]
        .chars()
        .next()
        .is_none_or(|next| next == '\n');
    if !starts_line || !ends_line {
        return Err(pragma_error(
            doc,
            format!("`{marker}` shares its line with other text"),
        ));
    }
    Ok(at)
}

/// Builds an [`Error::Pragma`] for this page.
fn pragma_error(doc: &dyn GeneratedDoc, detail: String) -> Error {
    Error::Pragma {
        path: doc.path().into(),
        label: doc.label().to_owned(),
        detail,
    }
}

/// Builds the [`Error::Drift`] that `--mode check` fails with, naming the first
/// line on which the page and the generator disagree.
fn drift(doc: &dyn GeneratedDoc, expected: &str, actual: &str) -> Error {
    const ABSENT: &str = "<no such line — the page ends before it>";

    let mut expected_lines = expected.lines();
    let mut actual_lines = actual.lines();
    let mut line = 0_usize;
    loop {
        line += 1;
        match (expected_lines.next(), actual_lines.next()) {
            (None, None) => {
                // Every line agrees, yet the bytes do not: the difference is in
                // a line terminator. Report it rather than claiming a match.
                return Error::Drift {
                    path: doc.path().into(),
                    line,
                    expected: format!("<{} bytes, differing only in line endings>", expected.len()),
                    actual: format!("<{} bytes>", actual.len()),
                };
            }
            (mine, theirs) if mine != theirs => {
                return Error::Drift {
                    path: doc.path().into(),
                    line,
                    expected: mine.unwrap_or(ABSENT).to_owned(),
                    actual: theirs.unwrap_or(ABSENT).to_owned(),
                };
            }
            _ => {}
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests may panic"
)]
mod tests {
    use super::{GeneratedDoc, drift, normalise_final_newline, splice};
    use crate::error::{Error, Result};

    /// A page whose content is whatever the test says it is.
    struct Fake(&'static str);

    impl GeneratedDoc for Fake {
        fn path(&self) -> &'static str {
            "docs/reference/fake.md"
        }
        fn label(&self) -> &'static str {
            "fake"
        }
        fn render(&self) -> Result<String> {
            Ok(self.0.to_owned())
        }
    }

    /// A page whose region holds `body`, verbatim between the pragmas.
    fn page(body: &str) -> String {
        format!(
            "# Title\n\nHand-written.\n\n<!-- Begin auto-generated fake -->\n{body}<!-- End \
             auto-generated fake -->\n\nMore hand-written prose.\n"
        )
    }

    /// The page a splice of `body` must produce: a blank line on each side of it.
    fn spliced_page(body: &str) -> String {
        page(&format!("\n{body}\n\n"))
    }

    #[test]
    fn splice_replaces_only_the_region() {
        let existing = page("stale\n");
        let spliced = splice(&Fake("fresh"), &existing, "fresh").unwrap();
        assert_eq!(spliced, spliced_page("fresh"));
        assert!(spliced.starts_with("# Title\n\nHand-written.\n\n"));
        assert!(spliced.ends_with("\n\nMore hand-written prose.\n"));
    }

    #[test]
    fn splice_surrounds_the_body_with_blank_lines() {
        // Python-Markdown reads an HTML comment as the start of a raw-HTML block
        // that runs to the next blank line: without these, the first generated
        // heading would be swallowed by the pragma instead of rendered.
        let spliced = splice(&Fake("## Heading"), &page(""), "## Heading").unwrap();
        assert!(
            spliced.contains("<!-- Begin auto-generated fake -->\n\n## Heading\n\n<!-- End"),
            "{spliced}"
        );
    }

    #[test]
    fn splice_is_idempotent() {
        let once = splice(&Fake("body"), &page("stale\n"), "body").unwrap();
        let twice = splice(&Fake("body"), &once, "body").unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn splice_normalises_the_blank_lines_around_the_body() {
        // A generator's trailing newline count must not decide the page's bytes,
        // or `--mode check` would fail on a difference nobody can see.
        let padded = splice(&Fake("body"), &page("stale\n"), "\n\nbody\n\n\n").unwrap();
        assert_eq!(padded, spliced_page("body"));
    }

    #[test]
    fn splice_accepts_an_empty_region() {
        let emptied = splice(&Fake(""), &page("stale\n"), "").unwrap();
        assert_eq!(emptied, page(""));
    }

    #[test]
    fn splice_refuses_a_page_without_pragmas() {
        let error = splice(&Fake("body"), "# Title\n\nNo pragmas here.\n", "body").unwrap_err();
        let Error::Pragma { detail, .. } = &error else {
            panic!("expected a pragma error, got {error:?}");
        };
        assert!(detail.contains("is missing"), "{detail}");
    }

    #[test]
    fn splice_refuses_a_doubled_pragma() {
        let doubled = format!("{}{}", page("body\n"), page("body\n"));
        let error = splice(&Fake("body"), &doubled, "body").unwrap_err();
        let Error::Pragma { detail, .. } = &error else {
            panic!("expected a pragma error, got {error:?}");
        };
        assert!(detail.contains("more than once"), "{detail}");
    }

    #[test]
    fn splice_refuses_a_pragma_sharing_its_line() {
        let inline = "<!-- Begin auto-generated fake --> and more\n<!-- End auto-generated fake \
                      -->\n";
        let error = splice(&Fake("body"), inline, "body").unwrap_err();
        let Error::Pragma { detail, .. } = &error else {
            panic!("expected a pragma error, got {error:?}");
        };
        assert!(detail.contains("shares its line"), "{detail}");
    }

    #[test]
    fn splice_refuses_an_inverted_pair() {
        let inverted = "<!-- End auto-generated fake -->\n<!-- Begin auto-generated fake -->\n";
        let error = splice(&Fake("body"), inverted, "body").unwrap_err();
        assert!(matches!(error, Error::Pragma { .. }), "{error:?}");
    }

    #[test]
    fn a_stripped_final_newline_is_no_longer_invisible() {
        // the blind spot. The splice copies the framing from disk, so a
        // page missing its final byte produced expected bytes missing it too and
        // `--mode check` compared them equal. Normalising is what makes the two
        // differ, which is what makes the gate able to report it.
        let page = spliced_page("body");
        let stripped = page.trim_end_matches('\n').to_owned();
        let spliced = splice(&Fake("body"), &stripped, "body").unwrap();
        assert_eq!(spliced, stripped, "the splice preserves the framing as-is");
        assert_eq!(normalise_final_newline(&spliced), page);
        assert_ne!(normalise_final_newline(&spliced), stripped);
    }

    #[test]
    fn normalising_the_final_newline_is_idempotent_and_collapses_extras() {
        let page = spliced_page("body");
        assert_eq!(normalise_final_newline(&page), page);
        assert_eq!(normalise_final_newline(&format!("{page}\n\n")), page);
    }

    #[test]
    fn drift_names_the_first_differing_line() {
        let error = drift(&Fake(""), "one\ntwo\nthree\n", "one\nTWO\nthree\n");
        let Error::Drift {
            path,
            line,
            expected,
            actual,
        } = &error
        else {
            panic!("expected a drift error, got {error:?}");
        };
        assert_eq!(path.to_string_lossy(), "docs/reference/fake.md");
        assert_eq!(*line, 2);
        assert_eq!(expected, "two");
        assert_eq!(actual, "TWO");
    }

    #[test]
    fn drift_reports_a_page_that_ends_early() {
        let error = drift(&Fake(""), "one\ntwo\n", "one\n");
        let Error::Drift { line, actual, .. } = &error else {
            panic!("expected a drift error, got {error:?}");
        };
        assert_eq!(*line, 2);
        assert!(actual.contains("no such line"), "{actual}");
    }
}
