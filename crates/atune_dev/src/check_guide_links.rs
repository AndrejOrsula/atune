//! `cargo dev check-guide-links` — every guide citation names a live page.
//!
//! # Why this is a separate command
//!
//! An earlier sweep de-internalised the public rustdoc: it replaced `repository-only`
//! citations with links to the guide. With no site deployed it had to use the
//! repository form — a `github.com/…/blob/main/docs/<page>.md` URL — which resolves
//! but points at the *source file* rather than at the published page, and pins a
//! moving `main` rather than a version. A later sweep moved all 131 of
//! them — 127 in the six documented crates, 4 republished onto generated pages — to
//! [`crate::markdown::SITE_PAGE_PREFIX`], and this command is what keeps them swept.
//!
//! It earns its place on the second check. Nothing in the tree notices today when a
//! doc comment cites a guide page that has been renamed or deleted: rustdoc does
//! not resolve URLs, `mkdocs build --strict` never sees a doc comment, and
//! `check-api-links` checks the API map rather than prose. A citation of `concepts/storage/` after
//! that page is renamed is a link that looks right in every review and 404s for
//! every reader.
//!
//! # The four checks
//!
//! 1. **No repository form survives.** No file spells any of
//!    [`REPOSITORY_DOCS_PREFIXES`] — both of GitHub's, the file form and the
//!    directory form. The sweep stays swept: a doc comment written next year cannot
//!    quietly reintroduce a repository link, which is how the first 131 accumulated.
//! 2. **Every site-absolute citation names `latest`, and a page and anchor that
//!    exist.** A `…/latest/<section>/<page>/` URL is parsed back to
//!    `docs/<section>/<page>.md`; its fragment is checked against the heading
//!    anchors the site renders for that page. This is the check nothing else in
//!    the tree can make.
//!
//!    The scan keys on the site *root*, so it finds a citation naming **any**
//!    version segment and then requires the segment to be
//!    [`markdown::SITE_VERSION`]. Keying on the whole `…/latest/` literal — which is
//!    what it once did — meant it could only ever see the
//!    citations that were already right: `…/atune/dev/concepts/nonexistent/` was not
//!    a citation to it at all, and passed every check while naming nothing. The
//!    exceptions are [`VERSION_EXEMPT`] and are printed on every green run.
//! 3. **No generated page under `docs/` carries a site-absolute URL.** Rule (4)'s
//!    invariant, checked over the files on disk rather than trusted:
//!    [`crate::markdown::site_links_page_relative`]
//!    is what makes such a URL page-relative, so one surviving means the rewrite did
//!    not fire — the page was hand-edited, the citation arrived in a spelling the
//!    rewrite refuses (an autolink or bare prose, neither of which has a
//!    page-relative form), or the rewrite no longer runs at all. The list of
//!    generated pages comes from [`generate_all::generators`], never from a constant
//!    here, so a tenth generator is covered by existing.
//! 4. **No doc comment of a registry crate cites the internal corpus.** A sweep took
//!    341 such lines out of the five crates that reach crates.io or `PyPI` and
//!    nothing stood guard over the result, so the invariant held only until somebody
//!    edited a doc comment. See [`REGISTRY_CRATES`] — including for the half that is
//!    *counted* rather than gated, and why.
//!
//! # What this command covers, and what it does not
//!
//! It reads every UTF-8 file in the repository except the directories in
//! [`SKIPPED`], symbolic links included and each target walked once, so a citation
//! in a doc comment, a README, a page, a workflow, a
//! manifest comment or a runtime message string is all equally in scope. That
//! breadth is the point: the 131 occurrences the sweep found lived in `.rs`, `.md`
//! and `.pyi` files, and two of them were `format!` strings a reader sees at run
//! time rather than doc comments at all.
//!
//! **Nothing is exempt.** The internal plan at the repository root is kept off the
//! site by `mkdocs.yml`, which publishes only `docs/`, but it obeys the same four
//! rules: a decision about links names the rule rather than quoting a form the
//! checks reject.
//!
//! A site URL under one of [`NOT_A_PAGE`] is skipped by check 2, and that is a
//! genuine gap rather than a tidy exclusion — see the constant.
//!
//! Three things it cannot see, each already owned elsewhere:
//!
//! - **whether a page-relative link resolves.** `mkdocs build --strict` with
//!   `validation.links.not_found` and `validation.links.anchors` does that, on every
//!   build, which is the whole reason rules (3) and (4) emit relative links at all.
//! - **whether a generated page equals what its generator would write.**
//!   `generate-all --mode check` does that. This command reads the file on
//!   disk, so the two are a pair in the same sense `--mode check` and
//!   `check-api-links` are: a hand-edited
//!   page that reintroduced an absolute URL fails *here*, and a generator that would
//!   emit one fails *there*.
//! - **whether a `docs.rs` URL is right.** `atune_derive` cannot use an intra-doc
//!   link — `atune` depends on it, so the reverse dependency does not exist — so its
//!   three citations are hand-spelled `docs.rs` URLs and must stay absolute. Nothing
//!   here or anywhere else resolves them; the anchor they name was verified against
//!   a real `cargo doc` tree by hand.

use crate::error::{Error, Result};
use crate::markdown::{self, SITE_PAGE_PREFIX};
use crate::{generate_all, generated_doc};
use core::result;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};
use std::{env, fs, io};

/// This command's name, for fail-closed error messages.
const CHECKER: &str = "check-guide-links";

/// The repository forms the first guide citations used, since swept away.
///
/// **Both of GitHub's spellings.** `blob/main/docs/<page>.md` is the one the sweep
/// met, because it is what the "copy link" button gives for a file; `tree/main/docs/`
/// is what it gives for a *directory*, and is what a hand-written citation of a
/// section — `…/tree/main/docs/howto/` — spells. Only the first was rejected, so the
/// second was a repository link check 1 existed to forbid and did not see.
///
/// Spelled in two halves on purpose. This checker reads its own source like every
/// other file in the tree, so a single literal here would make check 1 fail on the
/// file that implements it — and exempting this file would be a hole in exactly the
/// check whose value is that it has none. `concat!` resolves at compile time, so the
/// strings the scan uses are whole prefixes while the source carries no half in a
/// form the scan matches.
///
/// Each entry is the ref-and-kind segment, for quoting back the form actually
/// found, and the whole prefix the scan matches.
const REPOSITORY_DOCS_PREFIXES: [(&str, &str); 2] = [
    (
        "blob/main",
        concat!("https://github.com/AndrejOrsula/atune/", "blob/main/docs/"),
    ),
    (
        "tree/main",
        concat!("https://github.com/AndrejOrsula/atune/", "tree/main/docs/"),
    ),
];

/// Directory names never descended into.
///
/// `target` and `site` are build output (a target directory under another name
/// is recognised by its `CACHEDIR.TAG` in [`collect_files`]); `.git` is the object store. The
/// rest are caches a Python or Node toolchain leaves behind, which are not the
/// repository's documentation in any sense.
const SKIPPED: [&str; 8] = [
    ".git",
    "target",
    "site",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".venv",
];

/// Files allowed to name a version segment other than `latest`, with the reason.
///
/// The macro-link test exercises both the pre-release `dev` URL and a released
/// version URL, so it is exempt from the normal latest-version rule.
const VERSION_EXEMPT: [(&str, &str); 1] = [(
    "docs/_build/test_macros.py",
    "it asserts what the Rust-link resolver emits, and both resolver branches are \
     version segments — a test of the rule cannot be bound by the rule",
)];

/// The crates whose doc comments may not cite the internal plan.
///
/// The four crates published to crates.io plus `atune_py`, whose docstrings become
/// the `PyPI` page: a reader of `docs.rs` or `PyPI` cannot open a repository file.
/// The other crates' doc comments are counted rather than gated. publishes
/// every crate's reference at `/atune/<version>/api/rust/`, so a nonzero count is
/// debt that shows up on every green run.
const REGISTRY_CRATES: [&str; 5] = [
    "crates/atune_core/src",
    "crates/atune/src",
    "crates/atune_cli/src",
    "crates/atune_derive/src",
    "crates/atune_py/src",
];

/// The internal plan's file name, as a doc comment would spell it.
///
/// Two halves, for the reason [`REPOSITORY_DOCS_PREFIXES`] is: this file's own
/// source must not match the scan it implements.
const INTERNAL_CORPUS: &str = concat!("repository-only ", "document");

/// Where a guide page lives, for turning a site URL back into a file.
const DOCS_DIR: &str = "docs";

/// Site paths that are **not** published from a `docs/**.md` page, so check 2 has no
/// file to look for.
///
/// The site has four subtrees under each version, and only `api/python/` among
/// them is an mkdocs page (`docs/api/python.md`). The other three are copied in:
/// `api/rust/` is `cargo doc --workspace --all-features`, `demo/` is the
/// `atune_showcase` and `atune_gui` wasm builds, `bench/` is `benchmark.html`.
/// Parsing one of those back to `docs/api/rust/atune/trait.Storage.html.md` and
/// demanding the file is a question
/// with no answer, so they are skipped here — **and skipping them is a real gap**,
/// named rather than hidden: whether a page in the rustdoc tree exists is
/// `check-api-links`'s question, and `/demo/` and `/bench/` arrive with the deploy
/// that provisions them. What none of the three has today is any check that
/// *prose* naming one of them resolves. goes further and says prose should never
/// spell such a URL at all — it names a symbol and `api_links.yml` resolves it — so
/// the eventual right answer here is probably to reject rather than skip.
const NOT_A_PAGE: [&str; 3] = ["api/rust/", "demo/", "bench/"];

/// Runs the four checks, reporting every failure rather than the first.
///
/// Prints the number of citations it resolved, so a green run says what it looked
/// at: a check that passes silently is indistinguishable from a check that found
/// nothing to look at, which is the failure mode that cost this project four
/// times.
///
/// # Errors
///
/// One [`Error`] per offending link, each naming the file, the line and the link.
/// Collected rather than short-circuited, for the reason `check-api-links` collects
/// them: whoever has just renamed a page wants the whole list.
pub fn run() -> result::Result<(), Vec<Error>> {
    let root = generated_doc::repo_root();
    let mut files: Vec<PathBuf> = Vec::new();
    let mut visited = walked_before_the_scan(env::var_os("CARGO_TARGET_DIR").as_deref());
    if let Err(error) = collect_files(root, &mut files, &mut visited) {
        return Err(vec![error]);
    }
    files.sort();

    let mut report = ScanReport::default();
    for path in &files {
        scan_file(root, path, &mut report);
    }
    report.failures.extend(check_generated_pages(root));

    if report.failures.is_empty() {
        println!(
            "{} guide citation(s) in {} file(s) resolve to a page that exists",
            report.resolved, report.scanned
        );
        println!(
            "  not checked by design: a site URL under {} — copied into the site rather than \
             published from a `docs/**.md` page",
            NOT_A_PAGE.join(", ")
        );
        for (path, reason) in VERSION_EXEMPT {
            println!(
                "  may name a version other than `{}`: {path} — {reason}",
                markdown::SITE_VERSION
            );
        }
        report_internal_corpus(&report.corpus_debt);
        return Ok(());
    }
    Err(report.failures)
}

#[derive(Default)]
struct ScanReport {
    failures: Vec<Error>,
    resolved: usize,
    scanned: usize,
    corpus_debt: BTreeMap<String, usize>,
}

fn scan_file(root: &Path, path: &Path, report: &mut ScanReport) {
    let Some(relative) = relative_to_root(root, path) else {
        return;
    };
    let Some(text) = read_scanned_file(path, &relative, &mut report.failures) else {
        return;
    };
    report.scanned += 1;
    let registry = REGISTRY_CRATES.iter().any(|src| relative.starts_with(src));
    let crate_name = crate_of(&relative);
    for (number, line) in text.lines().enumerate() {
        scan_line(
            root,
            &relative,
            number + 1,
            line,
            registry,
            crate_name.as_deref(),
            report,
        );
    }
}

fn scan_line(
    root: &Path,
    relative: &str,
    line_number: usize,
    line: &str,
    registry: bool,
    crate_name: Option<&str>,
    report: &mut ScanReport,
) {
    report
        .failures
        .extend(check_repository_form(relative, line_number, line));
    match (registry, crate_name) {
        (true, _) => {
            report
                .failures
                .extend(check_internal_corpus(relative, line_number, line));
        }
        // Not gated, counted: the published `/api/rust/` tree carries these and
        // the number belongs on every run rather than in a note nobody re-reads.
        (false, Some(name)) if cites_corpus(line) => {
            *report.corpus_debt.entry(name.to_owned()).or_default() += 1;
        }
        _ => {}
    }
    for (segment, citation) in site_citations(line) {
        scan_citation(root, relative, line_number, segment, citation, report);
    }
}

fn scan_citation(
    root: &Path,
    relative: &str,
    line_number: usize,
    segment: &str,
    citation: &str,
    report: &mut ScanReport,
) {
    // Any version segment is found; only `latest` is a citation this
    // tree may write. Reported before the page test, because
    // `/dev/concepts/storage/` names a page that *does* exist and would
    // otherwise pass.
    if segment != markdown::SITE_VERSION {
        if !VERSION_EXEMPT.iter().any(|(path, _)| *path == relative) {
            report
                .failures
                .push(wrong_version(relative, line_number, segment, citation));
        }
        return;
    }
    if NOT_A_PAGE.iter().any(|tree| citation.starts_with(tree)) {
        return;
    }
    report.resolved += 1;
    report
        .failures
        .extend(check_page_exists(root, relative, line_number, citation));
}

/// Check 1: no repository form appears anywhere.
fn check_repository_form(relative: &str, line: usize, text: &str) -> Vec<Error> {
    let mut failures = Vec::new();
    // The form found is quoted back rather than a canonical one, so a `tree/main`
    // citation is not reported as a `blob/main` one the reader cannot find on the
    // line.
    for (form, prefix) in REPOSITORY_DOCS_PREFIXES {
        for (at, _) in text.match_indices(prefix) {
            let slug = markdown::url_slug(&text[at + prefix.len()..]);
            let page = slug.trim_end_matches(".md").trim_end_matches('/');
            failures.push(unclassifiable(format!(
                "{relative}:{line} links the guide by its repository source \
                 (`…/{form}/{DOCS_DIR}/{slug}`). That names the file rather than the published \
                 page, and pins a moving `main` rather than a version. Write \
                 `{SITE_PAGE_PREFIX}{page}/` — a doc comment needs the absolute form because \
                 `docs.rs` renders the same text, and the generators rewrite it page-relative \
                 wherever it is republished on this site"
            )));
        }
    }
    failures
}

/// Check 2: the page and optional anchor a site-absolute citation names exist.
fn check_page_exists(root: &Path, relative: &str, line: usize, citation: &str) -> Option<Error> {
    if has_unsafe_page_path(citation) {
        return Some(unclassifiable(format!(
            "{relative}:{line} cites `{SITE_PAGE_PREFIX}{citation}`, whose page path contains an \
             absolute, parent, or root component. Guide citations must stay within `{DOCS_DIR}/`"
        )));
    }
    let page = page_source(citation);
    let page_path = root.join(&page);
    let Ok(text) = fs::read_to_string(&page_path) else {
        return Some(unclassifiable(format!(
            "{relative}:{line} cites `{SITE_PAGE_PREFIX}{citation}`, and `{page}` does not exist or cannot be read"
        )));
    };
    if let Some((_, anchor)) = citation.split_once('#')
        && !heading_ids(&text).contains(anchor)
    {
        return Some(unclassifiable(format!(
            "{relative}:{line} cites `{SITE_PAGE_PREFIX}{citation}`, but `{page}` has no heading with the anchor `{anchor}`"
        )));
    }
    None
}

/// The heading anchors `MkDocs`' toc extension renders: each heading's slug.
///
/// The site does not enable `attr_list`, so a `{#id}` suffix is heading text,
/// slugged with the rest of the heading, not an explicit id.
fn heading_ids(text: &str) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut fence: Option<(char, usize)> = None;
    for index in 0..lines.len() {
        let Some(content) = heading_content(&lines, index, &mut fence) else {
            continue;
        };
        let mut slug = heading_slug(content);
        if !slug.is_empty() {
            let count = counts.entry(slug.clone()).or_default();
            if *count > 0 {
                slug.push('_');
                slug.push_str(&count.to_string());
            }
            *count += 1;
            ids.insert(slug);
        }
    }
    ids
}

fn is_fenced_line(trimmed: &str, fence: &mut Option<(char, usize)>) -> bool {
    let marker = trimmed.chars().next().filter(|ch| matches!(ch, '`' | '~'));
    let marker_len = marker.map_or(0, |ch| trimmed.chars().take_while(|at| *at == ch).count());
    if let Some((fence_char, fence_len)) = *fence {
        if marker == Some(fence_char) && marker_len >= fence_len {
            *fence = None;
        }
        return true;
    }
    if marker_len >= 3 {
        *fence = Some((marker.unwrap_or('`'), marker_len));
        return true;
    }
    false
}

fn heading_content<'a>(
    lines: &[&'a str],
    index: usize,
    fence: &mut Option<(char, usize)>,
) -> Option<&'a str> {
    let trimmed = lines[index].trim();
    if is_fenced_line(trimmed, fence) {
        return None;
    }
    let heading = trimmed
        .trim_start_matches('#')
        .strip_prefix(' ')
        .filter(|_| trimmed.starts_with('#'));
    if let Some(content) = heading {
        return Some(content.trim_end_matches('#').trim());
    }
    let setext = index > 0
        && (trimmed.chars().all(|ch| ch == '=') || trimmed.chars().all(|ch| ch == '-'))
        && !trimmed.is_empty();
    setext.then(|| lines[index - 1].trim())
}

fn heading_slug(content: &str) -> String {
    let plain = strip_heading_markup(content);
    let mut slug = String::new();
    let mut separator = false;
    for ch in plain.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if separator && !slug.is_empty() {
                slug.push('-');
            }
            separator = false;
            slug.push(ch);
        } else if ch.is_whitespace() || ch == '-' || !ch.is_ascii() {
            separator = true;
        }
    }
    slug
}

/// Removes Markdown link destinations and inline formatting before slugging.
///
/// A run of underscores between two alphanumeric characters (`foo_bar`,
/// `foo__bar`) is literal text, as in Python-Markdown, whose underscore
/// emphasis never opens or closes inside a word; the toc slug keeps it.
fn strip_heading_markup(content: &str) -> String {
    let chars: Vec<char> = content.chars().collect();
    let mut plain = String::new();
    let mut markup = HeadingMarkup::default();
    for (index, &ch) in chars.iter().enumerate() {
        if let Some(visible) = heading_markup_char(ch, index, &chars, &plain, &mut markup) {
            plain.push(visible);
        }
    }
    plain
}

#[derive(Default)]
struct HeadingMarkup {
    in_link_target: bool,
    in_html_tag: bool,
}

/// Returns a heading character after consuming Markdown syntax and destinations.
fn heading_markup_char(
    ch: char,
    index: usize,
    chars: &[char],
    plain: &str,
    markup: &mut HeadingMarkup,
) -> Option<char> {
    if consume_link_boundary(ch, plain, markup) || consume_html_boundary(ch, markup) {
        return None;
    }
    if markup.in_link_target || markup.in_html_tag {
        return None;
    }
    visible_heading_char(ch, index, chars)
}

/// Consumes a link destination delimiter while preserving the visible label.
fn consume_link_boundary(ch: char, plain: &str, markup: &mut HeadingMarkup) -> bool {
    if ch == '(' && plain.ends_with(']') {
        markup.in_link_target = true;
        true
    } else if ch == ')' && markup.in_link_target {
        markup.in_link_target = false;
        true
    } else {
        false
    }
}

/// Consumes an HTML tag delimiter while preserving text outside the tag.
fn consume_html_boundary(ch: char, markup: &mut HeadingMarkup) -> bool {
    if ch == '<' {
        markup.in_html_tag = true;
        true
    } else if ch == '>' && markup.in_html_tag {
        markup.in_html_tag = false;
        true
    } else {
        false
    }
}

/// Removes Markdown formatting punctuation while retaining visible characters.
fn visible_heading_char(ch: char, index: usize, chars: &[char]) -> Option<char> {
    match ch {
        '_' if is_intraword_underscore(chars, index) => Some(ch),
        '*' | '_' | '`' | '~' | '[' | ']' | '!' => None,
        _ => Some(ch),
    }
}

/// Whether the underscore run holding `chars[index]` has an alphanumeric
/// character on both sides.
fn is_intraword_underscore(chars: &[char], index: usize) -> bool {
    let start = chars[..index]
        .iter()
        .rposition(|&ch| ch != '_')
        .map_or(0, |at| at + 1);
    let end = chars[index..]
        .iter()
        .position(|&ch| ch != '_')
        .map_or(chars.len(), |at| index + at);
    let before = start.checked_sub(1).map(|at| chars[at]);
    let after = chars.get(end).copied();
    before.is_some_and(char::is_alphanumeric) && after.is_some_and(char::is_alphanumeric)
}

/// Whether a citation can escape the guide tree when mapped back to a source page.
fn has_unsafe_page_path(citation: &str) -> bool {
    let path = citation.split('#').next().unwrap_or(citation);
    let path = Path::new(path);
    path.is_absolute()
        || path.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
}

/// Check 3: no generated page under `docs/` publishes a site-absolute URL.
///
/// The list comes from the generator registry rather than from a constant, so it
/// covers a page added after this command was written.
///
/// This is the check `generate-all --mode check` cannot make, and the bite test
/// measured it: removing the rewrite call from
/// [`run_one`](crate::generated_doc::run_one) and re-running `--mode write` leaves
/// **`--mode check` green** — the file on disk equals what the generator now
/// produces — while four pages carry the absolute URL again. `--mode check` asks "is
/// the page what the generator
/// writes?"; this asks "is what the generator writes correct?", and a regression in
/// the rewrite itself is only visible to the second question.
fn check_generated_pages(root: &Path) -> Vec<Error> {
    let mut failures = Vec::new();
    for doc in generate_all::generators() {
        let page = doc.path();
        if !page.starts_with(DOCS_DIR) || !markdown::is_markdown(page) {
            continue;
        }
        let Ok(text) = fs::read_to_string(root.join(page)) else {
            failures.push(unclassifiable(format!(
                "the `{}` generator writes `{page}`, which cannot be read; run \
                 `cargo dev generate-all --mode write`",
                doc.label()
            )));
            continue;
        };
        for (number, line) in text.lines().enumerate() {
            for (segment, citation) in site_citations(line) {
                failures.push(unclassifiable(format!(
                    "{page}:{line} publishes the absolute URL `{root}{segment}/{citation}` on a \
                     *generated* page. A reader of `/0.1.0/` would be thrown to `/{segment}/`, \
                     and `mkdocs build --strict` cannot check an external URL. \
                     `markdown::site_links_page_relative` is what makes such a link \
                     page-relative, so one of three things happened: the page was hand-edited \
                     (run `cargo dev generate-all --mode write`); the citation reached it in a \
                     spelling the rewrite refuses — an autolink `<…>` or bare prose, neither of \
                     which has a page-relative form, so spell it `[text]({SITE_PAGE_PREFIX}…)` \
                     in the doc comment it comes from; or the rewrite itself no longer runs, \
                     which `--mode check` cannot see because it compares the page against \
                     whatever the generator now produces",
                    line = number + 1,
                    root = markdown::SITE_ROOT,
                )));
            }
        }
    }
    failures
}

/// Does this line cite the internal corpus from a rendered doc comment?
fn cites_corpus(text: &str) -> bool {
    let trimmed = text.trim_start();
    (trimmed.starts_with("///") || trimmed.starts_with("//!")) && text.contains(INTERNAL_CORPUS)
}

/// The crate a `crates/<name>/src/…` path belongs to.
fn crate_of(relative: &str) -> Option<String> {
    let rest = relative.strip_prefix("crates/")?;
    let (name, tail) = rest.split_once('/')?;
    tail.starts_with("src/").then(|| name.to_owned())
}

/// Prints what the published `/api/rust/` tree still carries, and from where.
fn report_internal_corpus(debt: &BTreeMap<String, usize>) {
    if debt.is_empty() {
        return;
    }
    let listed: Vec<String> = debt
        .iter()
        .map(|(name, count)| format!("{name} {count}"))
        .collect();
    let total: usize = debt.values().sum();
    println!(
        "  not gated, counted: {total} doc-comment line(s) cite `{INTERNAL_CORPUS}…` in crates \
         that reach no registry ({}) — they are published anyway, at \
         `/<version>/api/rust/`, because the API site publishes every crate's Rust reference there \
         precisely for not reaching docs.rs",
        listed.join(", ")
    );
}

/// Check 4: no doc comment of a registry crate cites the internal corpus.
///
/// A `///` or `//!` line only. A plain `//` was never in scope — the house rule draws the
/// boundary at what the comment is *about* and who can act on it, and a comment
/// rustdoc does not render reaches nobody who cannot open the file it cites.
fn check_internal_corpus(relative: &str, line: usize, text: &str) -> Option<Error> {
    let trimmed = text.trim_start();
    if !(trimmed.starts_with("///") || trimmed.starts_with("//!")) {
        return None;
    }
    if !text.contains(INTERNAL_CORPUS) {
        return None;
    }
    Some(unclassifiable(format!(
        "{relative}:{line} cites `{INTERNAL_CORPUS}…` in a doc comment. This crate's rustdoc is \
         published to a package registry — `docs.rs` for the four crates.io crates, PyPI for \
         `atune_py`'s docstrings — where the corpus is a plain-text reference to a file the \
         reader cannot open. A sweep took 341 such lines out of these five crates and \
         nothing has stood guard over the result since. The rule: if the fact is \
         user-relevant, link the guide page that states it — `{SITE_PAGE_PREFIX}<page>/`; if it \
         is a build note, move it to a plain `//` comment, out of the rendered docs; if the item \
         is private or inside a test, it was never in scope and the comment shape is what says so"
    )))
}

/// Every site-absolute citation on one line, as `(version segment, page path)`.
///
/// Keyed on the site *root*, so a citation naming any version is found. Keying on
/// the whole `…/latest/` literal meant the scan could only see the citations that
/// were already right — `…/atune/dev/concepts/nonexistent/` was not a citation to
/// it at all.
fn site_citations(text: &str) -> Vec<(&str, &str)> {
    text.match_indices(markdown::SITE_ROOT)
        .filter_map(|(at, _)| {
            markdown::site_version_segment(&text[at + markdown::SITE_ROOT.len()..])
        })
        .collect()
}

/// A citation naming a version segment this tree may not write.
fn wrong_version(relative: &str, line: usize, segment: &str, citation: &str) -> Error {
    unclassifiable(format!(
        "{relative}:{line} cites `{}{segment}/{citation}`, whose version segment is `{segment}` \
         and not `{}`. Prose names one version and one only: a doc comment is static text that \
         `docs.rs` renders as well as this site, so it cannot be page-relative, and `{}` is the \
         one alias that exists in every state of the project — before the first release it \
         aliases `dev`, and after it follows the newest release. Any other segment \
         pins the sentence to a version the release train has not chosen, and a reader of a \
         different version follows it out of the documentation they are reading. Write \
         `{SITE_PAGE_PREFIX}{citation}`",
        markdown::SITE_ROOT,
        markdown::SITE_VERSION,
        markdown::SITE_VERSION,
    ))
}

/// The `docs/` source file a site URL's path came from.
///
/// `concepts/storage/` is published from `docs/concepts/storage.md`; the version
/// root is published from `docs/index.md`. The fragment is preserved by the
/// caller and checked against this page's heading anchors.
fn page_source(citation: &str) -> String {
    let path = citation
        .split('#')
        .next()
        .unwrap_or(citation)
        .trim_end_matches('/');
    if path.is_empty() {
        return format!("{DOCS_DIR}/index.md");
    }
    format!("{DOCS_DIR}/{path}.md")
}

/// Every file under `directory`, skipping [`SKIPPED`] directory names.
///
/// **Symbolic links are followed**, to files and to directories alike.
/// [`std::fs::DirEntry::file_type`] does not follow one, so a linked page or source
/// file was neither `is_dir()` nor `is_file()` and fell out of the scan with no
/// diagnostic — including out of the file count that is a green run's only evidence
/// it looked at anything. This tree has eleven such links: ten `LICENSE-*` files
/// and `crates/atune/examples`, which is how cargo sees the examples
/// `cargo dev run-examples` runs.
///
/// `visited` holds the canonical path of every directory already walked, which does
/// two jobs at once: a link cycle terminates instead of hanging, and a directory
/// reachable by two routes — `crates/atune/examples` *is* `examples/rust` — is
/// walked once, so its citations are counted once.
fn collect_files(
    directory: &Path,
    into: &mut Vec<PathBuf>,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    // A directory that cannot be canonicalised is walked rather than skipped; the
    // `read_dir` below is the authority on whether it can be read at all.
    if let Ok(canonical) = directory.canonicalize()
        && !visited.insert(canonical)
    {
        return Ok(());
    }
    let entries = fs::read_dir(directory).map_err(|io| Error::io(directory, io))?;
    for entry in entries {
        let entry = entry.map_err(|io| Error::io(directory, io))?;
        collect_entry(&entry, into, visited)?;
    }
    Ok(())
}

fn collect_entry(
    entry: &fs::DirEntry,
    into: &mut Vec<PathBuf>,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let path = entry.path();
    let name = entry.file_name().to_string_lossy().into_owned();
    if SKIPPED.contains(&name.as_str()) {
        return Ok(());
    }
    let Some(kind) = entry_metadata(entry, &path)? else {
        return Ok(());
    };
    if kind.is_dir() {
        // Cargo tags every target directory it creates, whatever
        // `CARGO_TARGET_DIR` names it (CI uses `target-docs-build/` and others).
        if path.join("CACHEDIR.TAG").is_file() {
            return Ok(());
        }
        collect_files(&path, into, visited)?;
    } else if kind.is_file() {
        into.push(path);
    }
    Ok(())
}

fn entry_metadata(entry: &fs::DirEntry, path: &Path) -> Result<Option<fs::Metadata>> {
    // `metadata` follows the link; `file_type` would not. A broken link resolves
    // to nothing and is silently dropped, which is the one case that costs
    // nothing: it carries no text and names no file.
    match fs::metadata(path) {
        Ok(kind) => Ok(Some(kind)),
        Err(error)
            if error.kind() == io::ErrorKind::NotFound
                && entry.file_type().is_ok_and(|kind| kind.is_symlink()) =>
        {
            Ok(None)
        }
        // A dangling symlink has no target to scan. `DirEntry::file_type` does not
        // follow the link, so a regular file deleted mid-walk is not mistaken for
        // one. Every other metadata error means the walk is incomplete and is
        // reported with its repo-relative path.
        Err(error) => {
            let relative = relative_to_root(generated_doc::repo_root(), path)
                .unwrap_or_else(|| path.display().to_string());
            Err(Error::io(Path::new(&relative), error))
        }
    }
}

/// The directories [`collect_files`] treats as already walked: the active Cargo
/// target directory, when `CARGO_TARGET_DIR` names one that exists.
///
/// The `CACHEDIR.TAG` test in [`collect_files`] misses a target directory that
/// existed before Cargo first ran in it — the docs job's `target-docs-build/`,
/// which maturin creates — so the build output Cargo is writing right now is
/// named here instead.
fn walked_before_the_scan(target_dir: Option<&OsStr>) -> BTreeSet<PathBuf> {
    target_dir
        .and_then(|dir| Path::new(dir).canonicalize().ok())
        .into_iter()
        .collect()
}

/// A path as the repository-relative, `/`-separated string a message should name.
///
/// [`crate::generated_doc::repo_root`] is `…/crates/atune_dev/../..`, so a child path
/// carries the `../..` in the middle and cannot simply be string-stripped; it is
/// canonicalised on both sides first.
fn relative_to_root(root: &Path, path: &Path) -> Option<String> {
    let root = root.canonicalize().ok()?;
    let path = path.canonicalize().ok()?;
    Some(
        path.strip_prefix(&root)
            .ok()?
            .to_string_lossy()
            .replace('\\', "/"),
    )
}

/// Reads one discovered file, skipping only content that is not UTF-8.
fn read_scanned_file(path: &Path, relative: &str, failures: &mut Vec<Error>) -> Option<String> {
    match fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == io::ErrorKind::InvalidData => None,
        Err(error) => {
            failures.push(Error::io(Path::new(relative), error));
            None
        }
    }
}

/// Wraps a message as this command's fail-closed error.
fn unclassifiable(detail: String) -> Error {
    Error::unclassifiable(CHECKER, detail)
}

#[cfg(test)]
mod tests {
    use super::{NOT_A_PAGE, REPOSITORY_DOCS_PREFIXES, SITE_PAGE_PREFIX, VERSION_EXEMPT};
    use crate::test_support::TempDir;
    use crate::{generated_doc, markdown};
    use std::collections::BTreeSet;
    #[cfg(unix)]
    use std::fs::Permissions;
    #[cfg(unix)]
    use std::slice;
    use std::{fs, iter};

    /// The file form, which is the one the sweep met and the tests quote.
    const REPOSITORY_DOCS_PREFIX: &str = REPOSITORY_DOCS_PREFIXES[0].1;

    /// The page paths of one line's citations, dropping the version segment the
    /// scan now also returns.
    fn pages(text: &str) -> Vec<&str> {
        super::site_citations(text)
            .into_iter()
            .map(|(_, page)| page)
            .collect()
    }

    #[test]
    fn the_tree_passes_every_check() {
        // The gate itself, as a test: a change that reintroduces a repository link or
        // renames a guide page out from under a citation fails `cargo test` too,
        // rather than only in whichever job runs the command.
        if let Err(failures) = super::run() {
            let listed: Vec<String> = failures.iter().map(ToString::to_string).collect();
            panic!(
                "check-guide-links found {}:\n{}",
                failures.len(),
                listed.join("\n")
            );
        }
    }

    #[test]
    fn the_repository_form_is_rejected_with_the_site_form_to_use() {
        let line = format!("//! see [storage]({REPOSITORY_DOCS_PREFIX}concepts/storage.md)");
        let failures = super::check_repository_form("crates/atune/src/lib.rs", 12, &line);
        let [failure] = failures.as_slice() else {
            panic!("expected one failure, got: {failures:?}");
        };
        let message = failure.to_string();
        assert!(message.contains("crates/atune/src/lib.rs:12"), "{message}");
        assert!(
            message.contains(&format!("{SITE_PAGE_PREFIX}concepts/storage/")),
            "{message}"
        );
    }

    #[test]
    fn two_repository_links_on_one_line_are_two_failures() {
        let line = format!(
            "[a]({REPOSITORY_DOCS_PREFIX}concepts/storage.md) [b]({REPOSITORY_DOCS_PREFIX}concepts/determinism.md)"
        );
        assert_eq!(
            super::check_repository_form("docs/index.md", 1, &line).len(),
            2
        );
    }

    #[test]
    fn githubs_directory_form_is_rejected_too_and_quoted_as_itself() {
        // Only `blob/main/docs/` was matched, so a citation of a *section* — which is
        // what the "copy link" button gives for a directory, `tree/main/docs/` — was
        // a repository link check 1 could not see.
        let (form, prefix) = REPOSITORY_DOCS_PREFIXES[1];
        assert_eq!(form, "tree/main");
        let line = format!("//! the how-tos live at <{prefix}howto/>");
        let failures = super::check_repository_form("crates/atune/src/lib.rs", 3, &line);
        let [failure] = failures.as_slice() else {
            panic!("expected one failure, got: {failures:?}");
        };
        let message = failure.to_string();
        // Quoted back as the form actually written, not translated to the other one.
        assert!(message.contains("tree/main/docs/howto/"), "{message}");
        assert!(!message.contains("blob/main"), "{message}");
        assert!(
            message.contains(&format!("{SITE_PAGE_PREFIX}howto/")),
            "{message}"
        );
    }

    #[test]
    fn a_citation_naming_another_version_is_found_and_refused() {
        // Once, the scan keyed on the whole `…/latest/` literal, so it could
        // only see the citations that were already right. `…/atune/dev/…` was not a
        // citation to it — check 2 never ran on it, check 3 never saw it on a
        // generated page, and the rewrite left it verbatim. Nothing else in the
        // tree can see an external URL either, so the page it names could simply
        // not exist.
        let dev = format!("{}dev/concepts/nonexistent/", markdown::SITE_ROOT);
        assert_eq!(
            super::site_citations(&format!("see [x]({dev})")),
            vec![("dev", "concepts/nonexistent/")]
        );
        let pinned = format!("{}0.1.0/concepts/storage/", markdown::SITE_ROOT);
        assert_eq!(
            super::site_citations(&format!("see [x]({pinned})")),
            vec![("0.1.0", "concepts/storage/")]
        );
        // `latest` is the one that passes through to the page test.
        assert_eq!(
            super::site_citations(&format!("[x]({SITE_PAGE_PREFIX}concepts/storage/)")),
            vec![("latest", "concepts/storage/")]
        );
        // The site's own address is not a citation: no segment to check.
        assert_eq!(
            super::site_citations(markdown::SITE_ROOT),
            [] as [(&str, &str); 0]
        );

        let message =
            super::wrong_version("crates/atune/src/lib.rs", 9, "dev", "concepts/storage/")
                .to_string();
        assert!(message.contains("crates/atune/src/lib.rs:9"), "{message}");
        assert!(message.contains("is `dev` and not `latest`"), "{message}");
        // …and names the citation to write instead. `0.1.0` here would be a page
        // that *does* exist, which is why the segment is checked before the file.
        assert!(
            message.contains(&format!("{SITE_PAGE_PREFIX}concepts/storage/")),
            "{message}"
        );
    }

    #[test]
    fn a_registry_crate_may_not_cite_the_corpus_from_a_doc_comment() {
        // A sweep took 341 lines out of these five crates and nothing has stood
        // guard over the result since; the invariant held only until somebody edited
        // a doc comment.
        let corpus = format!("{}.md", super::INTERNAL_CORPUS);
        let doc = format!("/// The seeding contract (`{corpus}`).");
        let error = super::check_internal_corpus("crates/atune_core/src/lib.rs", 4, &doc).unwrap();
        let message = error.to_string();
        assert!(
            message.contains("crates/atune_core/src/lib.rs:4"),
            "{message}"
        );
        assert!(
            message.contains("published to a package registry"),
            "{message}"
        );
        // Both doc-comment shapes, and the indentation a nested item has.
        assert!(super::check_internal_corpus("x", 1, &format!("    //! see {corpus}")).is_some());
        // Plain `//` comments are ignored because rustdoc does not publish them.
        assert!(super::check_internal_corpus("x", 1, &format!("// see {corpus}")).is_none());
        assert!(super::check_internal_corpus("x", 1, "/// no citation here").is_none());
    }

    #[test]
    fn the_registry_crates_are_the_ones_that_reach_a_registry() {
        // The list is the gate's whole scope, so it is measured against the
        // manifests rather than trusted: a crate that becomes publishable and is not
        // added here is swept by nothing.
        use super::REGISTRY_CRATES;
        for src in REGISTRY_CRATES {
            let manifest = generated_doc::repo_root()
                .join(src.trim_end_matches("/src"))
                .join("Cargo.toml");
            let text = fs::read_to_string(&manifest).unwrap();
            // `atune_py` is `publish = false` and still reaches PyPI through the
            // wheel — the one entry the manifest cannot justify on its own.
            let publishable = !text.contains("publish = false");
            assert!(
                publishable || src.contains("atune_py"),
                "{src} is neither publishable nor `atune_py`"
            );
        }
        // …and the crates the gate does NOT cover are exactly the ones whose
        // citations the run reports as counted rather than gated.
        assert_eq!(REGISTRY_CRATES.len(), 5);
    }

    #[test]
    fn the_crate_a_source_path_belongs_to_is_read_from_the_path() {
        assert_eq!(
            super::crate_of("crates/atune_bench/src/lib.rs").as_deref(),
            Some("atune_bench")
        );
        assert_eq!(
            super::crate_of("crates/atune_bench/src/a/b.rs").as_deref(),
            Some("atune_bench")
        );
        // Not source: a manifest, a README, a test fixture outside `src/`.
        assert!(super::crate_of("crates/atune_bench/Cargo.toml").is_none());
        assert!(super::crate_of("crates/atune_bench/tests/x.rs").is_none());
        assert!(super::crate_of("docs/index.md").is_none());
    }

    #[test]
    fn the_one_file_that_may_name_a_version_is_named_and_still_needed() {
        // Measured, not asserted: the exempt file really does contain what the
        // check rejects everywhere else, so `the_tree_passes_every_check` cannot be
        // passing vacuously.
        let [(path, _)] = VERSION_EXEMPT.as_slice() else {
            panic!("expected one version exemption, got: {VERSION_EXEMPT:?}");
        };
        let text = fs::read_to_string(generated_doc::repo_root().join(path)).unwrap();
        let has_offending = text
            .lines()
            .flat_map(super::site_citations)
            .any(|(segment, _)| segment != markdown::SITE_VERSION);
        assert!(has_offending, "{path} no longer needs its exemption");
    }

    #[test]
    fn scanning_files_updates_counts_routes_and_keeps_source_line_numbers() {
        let fixture = TempDir::new("guide-links-scan-report");
        let root = fixture.path();
        let docs = root.join("docs/reference");
        fs::create_dir_all(&docs).unwrap();
        fs::write(docs.join("example.md"), "# Example\n").unwrap();

        let counted = root.join("crates/atune_dev/src/example.rs");
        fs::create_dir_all(counted.parent().unwrap()).unwrap();
        fs::write(
            &counted,
            format!(
                "//! cites {}.md\nSee [the page]({SITE_PAGE_PREFIX}reference/example/)\n",
                super::INTERNAL_CORPUS
            ),
        )
        .unwrap();

        let registry = root.join("crates/atune_core/src/lib.rs");
        fs::create_dir_all(registry.parent().unwrap()).unwrap();
        fs::write(
            &registry,
            format!("// build note\n/// cites {}.md\n", super::INTERNAL_CORPUS),
        )
        .unwrap();

        let mut report = super::ScanReport::default();
        super::scan_file(root, &counted, &mut report);
        assert_eq!(report.scanned, 1);
        assert_eq!(report.resolved, 1);
        assert_eq!(report.corpus_debt.get("atune_dev"), Some(&1));
        assert!(report.failures.is_empty(), "{:?}", report.failures);

        super::scan_file(root, &registry, &mut report);
        assert_eq!(report.scanned, 2);
        assert_eq!(report.resolved, 1);
        assert_eq!(report.corpus_debt.get("atune_dev"), Some(&1));
        let [failure] = report.failures.as_slice() else {
            panic!("expected one registry failure, got: {:?}", report.failures);
        };
        let message = failure.to_string();
        assert!(
            message.contains("crates/atune_core/src/lib.rs:2"),
            "{message}"
        );
    }

    #[test]
    fn markdown_link_boundaries_toggle_destination_state() {
        let mut markup = super::HeadingMarkup::default();

        assert!(!super::consume_link_boundary('(', "", &mut markup));
        assert!(!markup.in_link_target);
        assert!(super::consume_link_boundary('(', "]", &mut markup));
        assert!(markup.in_link_target);
        assert!(!super::consume_link_boundary('x', "]", &mut markup));
        assert!(markup.in_link_target);
        assert!(super::consume_link_boundary(')', "", &mut markup));
        assert!(!markup.in_link_target);
        assert!(!super::consume_link_boundary('x', "", &mut markup));
    }

    #[test]
    fn html_tag_boundaries_toggle_markup_state() {
        let mut markup = super::HeadingMarkup::default();

        assert!(super::consume_html_boundary('<', &mut markup));
        assert!(markup.in_html_tag);
        assert!(super::consume_html_boundary('>', &mut markup));
        assert!(!markup.in_html_tag);
        assert!(!super::consume_html_boundary('x', &mut markup));
    }

    #[test]
    fn a_citation_ending_a_sentence_keeps_the_page_and_drops_the_full_stop() {
        // The delimiter set stopped at `,` and not at `.`, so a bare citation closing
        // a sentence resolved to a page named `storage/.` and was reported missing:
        // a red on a citation that is correct, whose obvious repair is to break the
        // link. This `slug` and the rewrite's also disagreed about which
        // delimiters those were; both are `markdown::url_slug` now.
        let prose = format!("See {SITE_PAGE_PREFIX}concepts/storage/.");
        assert_eq!(pages(&prose), vec!["concepts/storage/"]);
        assert_eq!(
            super::page_source("concepts/storage/"),
            "docs/concepts/storage.md"
        );
        let quoted = format!("'{SITE_PAGE_PREFIX}concepts/storage/'");
        assert_eq!(pages(&quoted), vec!["concepts/storage/"]);
        let listed = format!("{SITE_PAGE_PREFIX}concepts/storage/; and");
        assert_eq!(pages(&listed), vec!["concepts/storage/"]);
        // …while a `.` *inside* the path is still part of it: the repository form
        // carries `.md`, and the rustdoc tree carries `trait.Storage.html`.
        let file = format!("[x]({REPOSITORY_DOCS_PREFIX}concepts/storage.md)");
        let message = super::check_repository_form("docs/index.md", 1, &file)[0].to_string();
        assert!(message.contains("concepts/storage.md"), "{message}");
        let rustdoc = format!("{SITE_PAGE_PREFIX}api/rust/atune/trait.Storage.html");
        assert_eq!(pages(&rustdoc), vec!["api/rust/atune/trait.Storage.html"]);
    }

    #[test]
    fn a_site_path_that_is_not_a_page_is_skipped_rather_than_demanded() {
        // `api/rust/`, `demo/` and `bench/` are copied into the site, not published
        // from `docs/**.md`, so there is no file for check 2 to look for. The skip is
        // stated in `NOT_A_PAGE` and printed on every green run.
        for tree in NOT_A_PAGE {
            assert!(
                format!("{tree}atune/trait.Storage.html").starts_with(tree),
                "{tree}"
            );
            // Without the skip the check would demand this, which nothing writes.
            assert!(
                !generated_doc::repo_root()
                    .join(super::page_source(&format!(
                        "{tree}atune/trait.Storage.html"
                    )))
                    .is_file()
            );
        }
    }

    #[test]
    fn a_citation_of_a_missing_page_names_the_file_it_looked_for() {
        let root = generated_doc::repo_root();
        assert!(
            super::check_page_exists(root, "crates/atune/src/lib.rs", 7, "concepts/storage/")
                .is_none()
        );
        let error =
            super::check_page_exists(root, "crates/atune/src/lib.rs", 7, "concepts/gone/").unwrap();
        let message = error.to_string();
        assert!(message.contains("docs/concepts/gone.md"), "{message}");
        assert!(message.contains("crates/atune/src/lib.rs:7"), "{message}");
    }

    #[test]
    fn a_cited_heading_anchor_is_checked_on_the_cited_markdown_page() {
        let fixture = TempDir::new("guide-link-anchors");
        let page = fixture.path().join("docs/reference/example.md");
        fs::create_dir_all(page.parent().unwrap()).unwrap();
        fs::write(
            &page,
            "# Example Page\n\n## Stable title {#stable-anchor}\n",
        )
        .unwrap();

        assert!(
            super::check_page_exists(
                fixture.path(),
                "crates/atune_dev/src/check_guide_links.rs",
                17,
                "reference/example/#example-page"
            )
            .is_none()
        );
        assert!(
            super::check_page_exists(
                fixture.path(),
                "crates/atune_dev/src/check_guide_links.rs",
                18,
                "reference/example/#stable-title-stable-anchor"
            )
            .is_none()
        );
        // Without `attr_list`, `{#stable-anchor}` renders as heading text, so
        // the site has no `#stable-anchor` fragment.
        assert!(
            super::check_page_exists(
                fixture.path(),
                "crates/atune_dev/src/check_guide_links.rs",
                18,
                "reference/example/#stable-anchor"
            )
            .is_some()
        );

        let error = super::check_page_exists(
            fixture.path(),
            "crates/atune_dev/src/check_guide_links.rs",
            19,
            "reference/example/#missing-anchor",
        )
        .unwrap();
        let message = error.to_string();
        assert!(
            message.contains("crates/atune_dev/src/check_guide_links.rs:19"),
            "{message}"
        );
        assert!(
            message.contains("reference/example/#missing-anchor"),
            "{message}"
        );
        assert!(message.contains("missing-anchor"), "{message}");
    }

    #[test]
    fn toc_ids_follow_the_configured_slug_and_duplicate_rules() {
        assert_eq!(
            super::heading_ids(
                "# First heading\n# First heading\n# A {#custom-id}\n# foo_bar\n# _emphasis_ \
                 and __init__\n# a.b\n"
            ),
            [
                "a-custom-id",
                "first-heading",
                "first-heading_1",
                "foo_bar",
                "emphasis-and-init",
                "ab"
            ]
            .into_iter()
            .map(str::to_owned)
            .collect()
        );
    }

    #[test]
    fn toc_heading_reader_handles_fences_setext_and_inline_markup() {
        assert_eq!(
            super::heading_ids(
                "# Before\n\n````rust\n# Hidden\n```\n# Still hidden\n````\n\
                 # After\n\n~~~\n# Also hidden\n~~~\n"
            ),
            ["before", "after"].into_iter().map(str::to_owned).collect()
        );
        assert_eq!(
            super::heading_ids("Setext title\n===========\n\nSecond title\n----------\n"),
            ["setext-title", "second-title"]
                .into_iter()
                .map(str::to_owned)
                .collect()
        );
        assert_eq!(
            super::heading_ids("# <em>Text</em> _emphasis_ foo_bar\n"),
            iter::once("text-emphasis-foo_bar".to_owned()).collect()
        );
    }

    #[test]
    fn cited_heading_anchors_follow_link_and_html_markup() {
        let fixture = TempDir::new("guide-link-markup-anchors");
        let page = fixture.path().join("docs/reference/example.md");
        fs::create_dir_all(page.parent().unwrap()).unwrap();
        let text = "# <a href=\"https://example.invalid/destination\">Linked label</a>\n\
                    # <em>HTML heading</em>\n";
        fs::write(&page, text).unwrap();

        assert_eq!(
            super::heading_ids(text),
            ["linked-label", "html-heading"]
                .into_iter()
                .map(str::to_owned)
                .collect()
        );

        for (line, anchor) in [(17, "linked-label"), (18, "html-heading")] {
            let result = super::check_page_exists(
                fixture.path(),
                "crates/atune_dev/src/check_guide_links.rs",
                line,
                &format!("reference/example/#{anchor}"),
            );
            assert!(
                result.is_none(),
                "expected cited anchor #{anchor} to exist; got {result:?}"
            );
        }
    }

    #[test]
    fn a_first_line_setext_marker_leaves_same_page_anchors_available() {
        let fixture = TempDir::new("guide-link-first-setext-marker");
        let page = fixture.path().join("docs/reference/example.md");
        fs::create_dir_all(page.parent().unwrap()).unwrap();
        fs::write(&page, "===\n# Existing heading\n").unwrap();

        let result = super::check_page_exists(
            fixture.path(),
            "crates/atune_dev/src/check_guide_links.rs",
            20,
            "reference/example/#existing-heading",
        );
        assert!(
            result.is_none(),
            "expected existing same-page anchor to resolve; got {result:?}"
        );

        let error = super::check_page_exists(
            fixture.path(),
            "crates/atune_dev/src/check_guide_links.rs",
            21,
            "reference/example/#missing-heading",
        )
        .expect("a missing same-page anchor must be rejected");
        let message = error.to_string();
        assert!(
            message.contains("crates/atune_dev/src/check_guide_links.rs:21"),
            "{message}"
        );
        assert!(message.contains("missing-heading"), "{message}");
    }

    #[test]
    fn a_parent_path_citation_is_rejected() {
        let error = super::check_page_exists(
            generated_doc::repo_root(),
            "crates/atune/src/lib.rs",
            12,
            "../repository-only/",
        )
        .expect("parent components must not resolve outside docs");
        let message = error.to_string();
        assert!(message.contains("crates/atune/src/lib.rs:12"), "{message}");
        assert!(message.contains("parent"), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_scanned_file_is_a_failure_when_permissions_are_enforced() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new("guide-links-unreadable");
        let root = dir.path();
        let path = root.join("unreadable.md");
        fs::write(&path, "content\n").unwrap();
        fs::set_permissions(&path, Permissions::from_mode(0o000)).unwrap();

        let mut files = Vec::new();
        let mut visited = BTreeSet::new();
        super::collect_files(root, &mut files, &mut visited).unwrap();
        assert_eq!(files.as_slice(), slice::from_ref(&path));

        let mut failures = Vec::new();
        let result = super::read_scanned_file(&files[0], "docs/unreadable.md", &mut failures);
        if result.is_some() {
            // Root and some ACL configurations can still read mode-000 files.
            return;
        }
        let [failure] = failures.as_slice() else {
            panic!("expected one failure, got: {failures:?}");
        };
        let message = failure.to_string();
        assert!(message.contains("docs/unreadable.md"), "{message}");
    }

    #[test]
    fn a_missing_regular_entry_is_not_mistaken_for_a_broken_symlink() {
        let dir = TempDir::new("guide-links-vanished-entry");
        let path = dir.path().join("vanished.md");
        fs::write(&path, "content\n").unwrap();
        let entry = fs::read_dir(dir.path()).unwrap().next().unwrap().unwrap();
        fs::remove_file(&path).unwrap();
        let _ = super::entry_metadata(&entry, &path).unwrap_err();
    }

    #[test]
    fn a_cargo_target_directory_under_any_name_is_not_scanned() {
        // CI points `CARGO_TARGET_DIR` at `target-docs-build/` inside the checkout
        // (an earlier source revision), and the rustdoc HTML there quotes `SITE_PAGE_PREFIX` as
        // `…/latest/&quot`, which the scan read as a citation of `docs/&quot.md`
        // (Documentation run 41743623063). Cargo marks every target directory it
        // creates with a `CACHEDIR.TAG`, whatever the directory is called.
        let dir = TempDir::new("guide-links-target-dir");
        let root = dir.path();
        fs::create_dir_all(root.join("target-docs-build/doc")).unwrap();
        fs::write(
            root.join("target-docs-build/CACHEDIR.TAG"),
            "Signature: 8a477f597d28d172789f06886806bc55\n",
        )
        .unwrap();
        fs::write(root.join("target-docs-build/doc/page.html"), "x\n").unwrap();
        fs::write(root.join("page.md"), "text\n").unwrap();

        let mut files = Vec::new();
        let mut visited = BTreeSet::new();
        super::collect_files(root, &mut files, &mut visited).unwrap();

        assert_eq!(files, vec![root.join("page.md")]);
    }

    #[test]
    fn the_active_cargo_target_directory_is_not_scanned_even_without_a_tag() {
        // Cargo writes `CACHEDIR.TAG` only into a target directory it creates. In
        // the docs job maturin creates `target-docs-build/maturin/` first, so the
        // tag never appears and Documentation run 41758081315 (an earlier source revision) still
        // scanned the rustdoc HTML there. `CARGO_TARGET_DIR` names it either way.
        let dir = TempDir::new("guide-links-active-target");
        let root = dir.path();
        fs::create_dir_all(root.join("target-docs-build/maturin")).unwrap();
        fs::create_dir_all(root.join("target-docs-build/doc")).unwrap();
        fs::write(root.join("target-docs-build/doc/page.html"), "x\n").unwrap();
        fs::write(root.join("page.md"), "text\n").unwrap();

        let target = root.join("target-docs-build");
        let mut visited = super::walked_before_the_scan(Some(target.as_os_str()));
        let mut files = Vec::new();
        super::collect_files(root, &mut files, &mut visited).unwrap();

        assert_eq!(files, vec![root.join("page.md")]);
        // Unset, or naming nothing that exists, it seeds nothing.
        assert!(super::walked_before_the_scan(None).is_empty());
        let absent = root.join("absent");
        assert!(super::walked_before_the_scan(Some(absent.as_os_str())).is_empty());
    }

    #[test]
    fn a_citation_is_found_in_every_spelling_the_tree_uses() {
        // The three the sweep met: an inline link, an autolink, and a bare URL in a
        // runtime message string. Check 2 has to see all of them — a page rename
        // breaks a citation regardless of the brackets around it.
        let inline = format!("[x]({SITE_PAGE_PREFIX}howto/resume-and-scale/), and");
        assert_eq!(pages(&inline), vec!["howto/resume-and-scale/"]);
        let auto = format!("See <{SITE_PAGE_PREFIX}howto/resume-and-scale/>");
        assert_eq!(pages(&auto), vec!["howto/resume-and-scale/"]);
        let bare = format!("See {SITE_PAGE_PREFIX}howto/resume-and-scale/ for more");
        assert_eq!(pages(&bare), vec!["howto/resume-and-scale/"]);
        assert_eq!(pages("nothing to see"), [] as [&str; 0]);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_is_followed_once_and_a_cycle_terminates() {
        // `DirEntry::file_type` does not follow a link, so a symlinked page was
        // neither `is_dir()` nor `is_file()` and left the scan silently — including
        // the file count that is a green run's only evidence it read anything.
        // Eleven links in this tree were outside the scan: ten `LICENSE-*` files and
        // `crates/atune/examples`.
        use std::collections::BTreeSet;
        use std::os::unix::fs as unix_fs;
        use std::path::PathBuf;

        let dir = TempDir::new("guide-links-symlinks");
        let root = dir.path();
        fs::create_dir_all(root.join("real")).unwrap();
        fs::write(root.join("real/page.md"), "text\n").unwrap();
        unix_fs::symlink(root.join("real/page.md"), root.join("linked.md")).unwrap();
        unix_fs::symlink(root.join("real"), root.join("linked-dir")).unwrap();
        unix_fs::symlink(root.join("absent.md"), root.join("broken.md")).unwrap();
        // The cycle: a directory that contains a link back to its own parent.
        unix_fs::symlink(root, root.join("real/loop")).unwrap();

        let mut files = Vec::new();
        let mut visited = BTreeSet::new();
        super::collect_files(root, &mut files, &mut visited).unwrap();
        files.sort();

        assert!(files.contains(&root.join("linked.md")), "{files:?}");
        // A broken link carries no text and names no file: the one silent case.
        assert!(!files.contains(&root.join("broken.md")), "{files:?}");
        // `linked-dir` *is* `real`, so the page under it is reached once rather than
        // twice — the same dedup that terminates the cycle above. Which of the two
        // routes wins is `read_dir` order and does not matter; that there is exactly
        // one does.
        let pages: Vec<&PathBuf> = files
            .iter()
            .filter(|path| path.file_name().is_some_and(|name| name == "page.md"))
            .collect();
        let [page] = pages.as_slice() else {
            panic!("expected one page, got: {files:?}");
        };
        assert_eq!(
            page.canonicalize().unwrap(),
            root.join("real/page.md").canonicalize().unwrap()
        );
    }

    #[test]
    fn a_url_maps_back_to_the_page_that_publishes_it() {
        assert_eq!(
            super::page_source("concepts/storage/"),
            "docs/concepts/storage.md"
        );
        // mkdocs' directory URLs mean the trailing slash is optional in practice.
        assert_eq!(
            super::page_source("concepts/storage"),
            "docs/concepts/storage.md"
        );
        assert_eq!(
            super::page_source("concepts/storage/#backends"),
            "docs/concepts/storage.md"
        );
        assert_eq!(super::page_source(""), "docs/index.md");
    }
}
