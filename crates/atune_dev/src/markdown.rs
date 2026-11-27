//! Turning documentation *written for another reader* into Markdown.
//!
//! Two kinds of prose reach a generated page: clap's help text and rustdoc doc
//! comments. Neither is Markdown a page can paste verbatim — help text is
//! soft-wrapped for a terminal, and a doc comment links with `[`Item`]` shortcuts
//! that mean nothing outside rustdoc. Both conversions live here so that all
//! three generators do them the same way.
//!
//! A third conversion joined them later, and it is the mirror image of the
//! first two: a doc comment that cites the guide must spell an **absolute** site
//! URL, because `docs.rs` renders the same text and a relative path there means
//! nothing — but a *page on this site* republishing that URL would send a reader
//! of `/0.1/reference/catalog/` to `/latest/`, and would be a string
//! `mkdocs build --strict` never checks. [`site_links_page_relative`] is the one
//! place that resolves it.

use crate::error::{Error, Result};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// Splits prose into paragraphs, each collapsed onto one line.
///
/// A blank line separates paragraphs; a soft line break inside one does not, and
/// keeping it would end an enclosing Markdown list item.
pub fn paragraphs(text: &str) -> Vec<String> {
    text.split("\n\n")
        .map(one_line)
        .filter(|block| !block.is_empty())
        .collect()
}

/// Collapses one paragraph's soft wrapping into a single line.
pub fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Splits a doc comment into its `#`-headed sections.
///
/// Rustdoc's convention is that a module's documentation opens with a summary and
/// then uses `#` for its sections, which on a page that already has an `<h1>` are
/// one level too high. Splitting them is what lets a generator publish the sections
/// it wants under headings of its own. Everything before the first heading is
/// dropped: it is the summary, and a page states its own subject.
///
/// A `#` inside a fenced code block is a comment, not a heading.
#[must_use]
pub fn sections(lines: &[String]) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut fences = Fences::default();
    for line in lines {
        let in_fence = fences.line(line);
        match line.strip_prefix("# ") {
            Some(title) if !in_fence => sections.push((title.trim().to_owned(), String::new())),
            _ => {
                if let Some((_, body)) = sections.last_mut() {
                    body.push_str(line);
                    body.push('\n');
                }
            }
        }
    }
    sections
}

/// Demotes every `##`-or-deeper heading in a section's body by two levels.
///
/// A section published as `###` carries its own `##` subsections, which have to
/// move down with it or the page's outline inverts. Fenced blocks are left alone.
#[must_use]
pub fn demote_headings(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let mut fences = Fences::default();
    for line in body.lines() {
        if !fences.line(line) && line.starts_with("##") {
            out.push_str("##");
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim_end_matches('\n').to_owned()
}

/// Wraps `text` in a code span that survives backticks inside it.
///
/// A `thiserror` message is full of them — it quotes the parameter name — and a
/// single-backtick span would end at the first one, publishing the rest of the
/// message as prose. The fix is the one Markdown specifies: a fence longer than
/// the longest run of backticks inside, plus a space of padding when the content
/// itself starts or ends with one.
pub fn code_span(text: &str) -> String {
    let mut longest = 0_usize;
    let mut run = 0_usize;
    for character in text.chars() {
        if character == '`' {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    let fence = "`".repeat(longest + 1);
    let padding = if text.starts_with('`') || text.ends_with('`') {
        " "
    } else {
        ""
    };
    format!("{fence}{padding}{text}{padding}{fence}")
}

/// Resolves rustdoc's reference-style link definitions, then removes them.
///
/// A doc comment often writes `[`Space`]` in the prose and puts
/// `[`Space`]: https://docs.rs/atune` on a line of its own at the bottom. Left
/// alone, the definition line would be published as a stray paragraph and the
/// shortcut would lose its URL. Each definition whose target is a real URL is
/// inlined into every use of its label; a definition whose target is a Rust item
/// path is dropped, leaving the shortcut for
/// [`strip_intra_doc_links`] to turn into a code span.
///
/// Lines inside a fenced code block are left alone, both ways: a fence can
/// legitimately contain something shaped like a definition, and a shortcut
/// spelled inside one is code, not a link, so a definition outside the fence
/// does not rewrite it.
#[must_use]
pub fn resolve_reference_links(text: &str) -> String {
    let mut definitions: Vec<(String, String)> = Vec::new();
    let mut kept: Vec<(bool, &str)> = Vec::new();
    let mut fences = Fences::default();

    for line in text.lines() {
        let inside = fences.line(line);
        match definition(line) {
            Some((label, target)) if !inside => definitions.push((label, target)),
            _ => kept.push((inside, line)),
        }
    }

    let urls: Vec<(String, String)> = definitions
        .into_iter()
        .filter(|(_, target)| target.starts_with("http://") || target.starts_with("https://"))
        .map(|(label, target)| (format!("[{label}]"), format!("[{label}]({target})")))
        .collect();
    // Line by line is the same rewrite as over the joined text: a label comes
    // from a single definition line, so no `[label]` spans a line break.
    let lines: Vec<String> = kept
        .into_iter()
        .map(|(inside, line)| {
            let mut line = line.to_owned();
            if !inside {
                for (shortcut, link) in &urls {
                    line = line.replace(shortcut, link);
                }
            }
            line
        })
        .collect();
    lines.join("\n")
}

/// The destinations of explicit inline and reference-style Markdown links.
///
/// Fenced and inline code are not links. Reference definitions are returned
/// only when a matching shortcut or full reference appears in prose.
#[must_use]
pub(crate) fn explicit_link_targets(text: &str) -> Vec<String> {
    let mut definitions = BTreeMap::new();
    let mut prose = Vec::new();
    for (fenced, run) in fence_runs(text) {
        if fenced {
            continue;
        }
        for line in run.lines() {
            if let Some((label, target)) = definition(line) {
                definitions.insert(
                    normalize_reference_label(&label),
                    reference_destination(&target),
                );
            } else {
                prose.push(line);
            }
        }
    }

    let mut targets = Vec::new();
    for line in prose {
        link_targets_in_line(line, &definitions, &mut targets);
    }
    targets
}

fn normalize_reference_label(label: &str) -> String {
    label
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn reference_destination(target: &str) -> String {
    let target = target.trim();
    if let Some(angled) = target.strip_prefix('<') {
        return angled
            .find('>')
            .map_or_else(|| target.to_owned(), |end| angled[..end].to_owned());
    }
    target
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_owned()
}

fn link_targets_in_line(
    line: &str,
    definitions: &BTreeMap<String, String>,
    targets: &mut Vec<String>,
) {
    let mut at = 0;
    while at < line.len() {
        let tail = &line[at..];
        let Some(character) = tail.chars().next() else {
            break;
        };
        if character == '`' {
            let run = tail.chars().take_while(|&ch| ch == '`').count();
            let marker = "`".repeat(run);
            if let Some(end) = tail[run..].find(&marker) {
                at += run + end + run;
            } else {
                at += run;
            }
            continue;
        }
        if character != '[' || (at > 0 && line.as_bytes()[at - 1] == b'\\') {
            at += character.len_utf8();
            continue;
        }

        let label_start = at + 1;
        let Some(label_end_rel) = line[label_start..].find(']') else {
            break;
        };
        let label_end = label_start + label_end_rel;
        let label = &line[label_start..label_end];
        let after_label = label_end + 1;
        let (target, after_link) = target_after_label(line, label, after_label, definitions);
        if let Some(target) = target {
            targets.push(target);
        }
        at = after_link.max(after_label);
    }
}

fn target_after_label(
    line: &str,
    label: &str,
    after_label: usize,
    definitions: &BTreeMap<String, String>,
) -> (Option<String>, usize) {
    if let Some(after_open) = line[after_label..].strip_prefix('(') {
        let target = inline_destination(after_open).filter(|target| !target.is_empty());
        return (target, after_label + 1);
    }

    let (reference, after_reference) = reference_after_label(line, label, after_label);
    let target = reference.and_then(|reference| {
        definitions
            .get(&normalize_reference_label(reference))
            .cloned()
    });
    (target, after_reference)
}

fn reference_after_label<'a>(
    line: &'a str,
    label: &'a str,
    after_label: usize,
) -> (Option<&'a str>, usize) {
    let tail = &line[after_label..];
    let (tail, had_space) = match tail.as_bytes().first().copied() {
        Some(b' ' | b'\t') => (&tail[1..], true),
        _ => (tail, false),
    };
    let Some(after_open) = tail.strip_prefix('[') else {
        return if had_space {
            (None, after_label)
        } else {
            (Some(label), after_label)
        };
    };
    let Some(close) = after_open.find(']') else {
        return (None, after_label);
    };
    let reference = if close == 0 {
        label
    } else {
        &after_open[..close]
    };
    let consumed = usize::from(had_space) + 1 + close + 1;
    (Some(reference), after_label + consumed)
}

fn inline_destination(after_open: &str) -> Option<String> {
    let destination = after_open.trim_start();
    if let Some(angled) = destination.strip_prefix('<') {
        let end = angled.find('>')?;
        return Some(angled[..end].to_owned());
    }
    let end = destination
        .find(|character: char| character.is_whitespace() || character == ')')
        .unwrap_or(destination.len());
    Some(destination[..end].to_owned())
}

/// Tracks fenced code blocks line by line, so every rewrite in this module
/// agrees on where a fence is.
///
/// A fence follows `CommonMark`: at most three spaces of indentation, then a run
/// of at least three backticks or tildes (a backtick fence's info string has no
/// backtick). It closes on a run of the same character at least as long, with
/// nothing after it. A line indented four spaces is indented code, never a
/// fence.
#[derive(Default)]
struct Fences {
    /// The open fence's character and run length.
    open: Option<(char, usize)>,
}

impl Fences {
    /// Feeds the next line and reports whether it is fenced; the fence lines
    /// themselves count as fenced.
    fn line(&mut self, line: &str) -> bool {
        let unindented = line.trim_start_matches(' ');
        let marker = if line.len() - unindented.len() <= 3 {
            fence_marker(unindented)
        } else {
            None
        };
        match (self.open, marker) {
            (None, Some((character, run, _))) => {
                self.open = Some((character, run));
                true
            }
            (Some((open, length)), Some((character, run, true)))
                if character == open && run >= length =>
            {
                self.open = None;
                true
            }
            (Some(_), _) => true,
            (None, None) => false,
        }
    }
}

/// The fence character, run length, and whether nothing follows the run, if
/// `text` starts with a fence marker.
fn fence_marker(text: &str) -> Option<(char, usize, bool)> {
    let character = text.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let run = text.chars().take_while(|&c| c == character).count();
    if run < 3 {
        return None;
    }
    // Both fence characters are one byte, so `run` is also a byte offset.
    let rest = &text[run..];
    if character == '`' && rest.contains('`') {
        return None;
    }
    Some((character, run, rest.trim().is_empty()))
}

/// Splits `text` into its runs outside and inside fenced code blocks.
///
/// Each run is `(fenced, text)`, the fence lines themselves belong to the fenced
/// run they delimit, and the runs concatenate back to `text` byte for byte. An
/// unclosed fence runs to the end of the text.
fn fence_runs(text: &str) -> Vec<(bool, &str)> {
    let mut runs = Vec::new();
    let mut fences = Fences::default();
    let mut start = 0_usize;
    let mut offset = 0_usize;
    let mut current = false;
    for line in text.split_inclusive('\n') {
        let in_fence = fences.line(line);
        if in_fence != current {
            if start < offset {
                runs.push((current, &text[start..offset]));
            }
            start = offset;
            current = in_fence;
        }
        offset += line.len();
    }
    if start < text.len() {
        runs.push((current, &text[start..]));
    }
    runs
}

/// Splits a `[label]: target` line into its two halves.
fn definition(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim();
    let inner = trimmed.strip_prefix('[')?;
    let close = inner.find("]: ")?;
    let remainder = inner[close + 3..].trim();
    let target = if let Some(angled) = remainder.strip_prefix('<') {
        let end = angled.find('>')?;
        &angled[..end]
    } else {
        remainder.split_whitespace().next()?
    };
    (!target.is_empty()).then(|| (inner[..close].to_owned(), target.to_owned()))
}

/// Rewrites rustdoc's intra-doc links into plain text.
///
/// A doc comment links an item by its Rust path, which rustdoc resolves and a
/// static site cannot: published as-is it becomes a link to a target that is not a
/// URL, and `mkdocs --strict` is right to reject it.
/// The label is kept, the unresolvable target is dropped, and a real URL is left
/// alone. Turning these into deep links into the Rust reference is the *api-links*
/// generator's job, which owns the identifier → URL map; guessing the URLs
/// here would be inventing structure the repository does not yet have.
///
/// Both rustdoc spellings are understood — `` [`Item`](path) `` and the
/// prose-labelled `[what it is](path)`, which the generators met in
/// `atune_core::space::dsl`'s grammar documentation. An *ordinary* Markdown link,
/// whose target is a page or an anchor rather than a Rust path, is left exactly
/// as written. A fenced code block is left byte for byte as written: what looks
/// like a link inside one is code.
///
/// # Errors
///
/// [`Error::Unclassifiable`] on a link this function cannot classify — a code-span
/// label pointing at a target that is neither a URL nor a Rust item path, or a
/// path-shaped target that survives the rewrite. Fail-closed: a link is either
/// understood or the run stops.
pub fn strip_intra_doc_links(generator: &'static str, text: &str) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    for (fenced, run) in fence_runs(text) {
        if fenced {
            out.push_str(run);
        } else {
            out.push_str(&strip_run(generator, run)?);
        }
    }
    Ok(out)
}

/// [`strip_intra_doc_links`] over one run of prose outside any fence.
///
/// A fenced code block is code: a `[x](a::b)` inside one is Rust or TOML that
/// happens to look like a link, and the surviving-link guard below would
/// otherwise refuse a page for quoting it.
fn strip_run(generator: &'static str, text: &str) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find(']') else {
            // An unbalanced `[` is prose, not a link.
            out.push_str(&rest[open..]);
            return Ok(out);
        };
        let label = &after[..close];
        rest = &after[close + 1..];

        let target = rest.strip_prefix('(').and_then(|tail| {
            tail.find(')').map(|end| {
                let target = &tail[..end];
                rest = &tail[end + 1..];
                target
            })
        });
        // A code-span label is rustdoc's own spelling of an item link; a plain
        // one may equally be prose that happens to sit in brackets, so it is
        // only ever rewritten when its target proves it is a link.
        let span = label.starts_with('`') && label.ends_with('`') && label.len() > 1;
        append_link(generator, label, target, span, &mut out)?;
    }
    out.push_str(rest);

    // Any surviving `](…::…)` is an intra-doc link this function did not
    // understand. Generic rather than a list of five module prefixes: the list
    // could not see `](atune_facade::…)`, and every future rename would need a
    // sixth entry nobody would remember to add.
    if let Some(at) = surviving_path_link(&out) {
        return Err(Error::unclassifiable(
            generator,
            format!(
                "an intra-doc link survived the rewrite near `{}`; it needs handling before the \
                 page can be published",
                // By characters, not bytes: this prose is full of em dashes
                // and section signs, and a byte slice could land inside one.
                out[at..].chars().take(48).collect::<String>()
            ),
        ));
    }
    Ok(out)
}

fn append_link(
    generator: &'static str,
    label: &str,
    target: Option<&str>,
    span: bool,
    out: &mut String,
) -> Result<()> {
    match target {
        // A real link survives untouched.
        Some(url) if url.starts_with("http://") || url.starts_with("https://") => {
            let _ = write!(out, "[{label}]({url})");
        }
        Some(path) if is_item_path(path) => out.push_str(label),
        Some(other) if span => {
            return Err(Error::unclassifiable(
                generator,
                format!(
                    "the doc comment links {label} to `{other}`, which is neither a URL nor \
                     a Rust item path; teach `markdown::strip_intra_doc_links` about it rather \
                     than publishing it"
                ),
            ));
        }
        // An ordinary Markdown link to a page or an anchor.
        Some(other) => {
            let _ = write!(out, "[{label}]({other})");
        }
        None if span => out.push_str(label),
        // Prose in brackets, kept exactly as written.
        None => {
            let _ = write!(out, "[{label}]");
        }
    }
    Ok(())
}

/// The byte offset of a `](…::…)` link target that survived the rewrite.
fn surviving_path_link(text: &str) -> Option<usize> {
    let mut from = 0_usize;
    while let Some(at) = text[from..].find("](") {
        let at = from + at;
        let tail = &text[at + 2..];
        match tail.find(')') {
            Some(end) if tail[..end].contains("::") => return Some(at),
            Some(end) => from = at + 2 + end,
            None => return None,
        }
    }
    None
}

/// This site's own pages, absolute, as a doc comment has to spell them.
///
/// `mkdocs.yml` sets `site_url: https://andrejorsula.github.io/atune/` and builds
/// directory URLs, and `mike` inserts the version segment — so `docs/x/y.md`
/// publishes at `<site>/<version>/x/y/`. `latest` is the alias guaranteed to exist
/// for every state of the project: before the first release it aliases `dev`, and
/// from the first release it follows the newest released version.
///
/// **This is the only version segment prose may cite, and that is now enforced
/// rather than assumed**. Detection keys on
/// [`SITE_ROOT`] instead — any `…/atune/<segment>/…` URL is *found* — while the
/// segment itself must be `latest`. Before that, the whole literal was what
/// [`site_links_page_relative`] and `check_guide_links`'s second and third checks
/// matched on, so a citation of any other segment was invisible to all three: a
/// doc comment carrying `…/atune/dev/concepts/nonexistent/` was republished
/// verbatim onto a generated page, named a page that does not exist, and left
/// `cargo dev check-guide-links` green — with nothing else in the tree able to see
/// it, because rustdoc, `mkdocs --strict` and an offline link check all ignore an
/// external URL by construction.
pub const SITE_PAGE_PREFIX: &str = "https://andrejorsula.github.io/atune/latest/";

/// The published site's root, one segment above [`SITE_PAGE_PREFIX`].
///
/// What *detection* keys on. A version segment is data, so a scan that hard-codes
/// one can only ever see the citations that are already right — which is the
/// difference between a check and a coincidence. [`site_version_segment`] splits a
/// match into its segment and the page path after it.
pub const SITE_ROOT: &str = "https://andrejorsula.github.io/atune/";

/// The version segment the rewrite and the checkers require prose to cite.
pub const SITE_VERSION: &str = "latest";

/// Splits the tail of a [`SITE_ROOT`] match into its version segment and the rest.
///
/// `None` when there is no `/` to split on — `…/atune/` at the end of a sentence
/// is the site's own address rather than a page citation, and a bare
/// `…/atune/concepts` with no trailing slash cannot be told from a version segment
/// named `concepts`; both are left to the caller to ignore.
#[must_use]
pub fn site_version_segment(tail: &str) -> Option<(&str, &str)> {
    let slug = url_slug(tail);
    let (segment, page) = slug.split_once('/')?;
    if segment.is_empty() {
        return None;
    }
    Some((segment, page))
}

/// The directory a generated page must live under for its links to be rewritable.
const DOCS_DIR: &str = "docs/";

/// The only spelling from which a site URL can be made page-relative: the target
/// half of a Markdown inline link.
const INLINE_LINK_OPEN: &str = "](";

/// Is `path` a Markdown page?
///
/// Read through [`Path`] rather than compared as a suffix, so the
/// question is answered the same way in the three places that ask it — here, in the
/// generator driver, and in `check-guide-links`.
#[must_use]
pub fn is_markdown(path: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("md"))
}

/// Rewrites this site's absolute page URLs into page-relative Markdown links.
///
/// A doc comment cites the guide with [`SITE_PAGE_PREFIX`] because the same text is
/// rendered by `docs.rs`, where a relative path is meaningless. When a generator
/// inlines that prose into a page of this *same* site, republishing the absolute
/// URL costs two real things:
///
/// - a reader of `/0.1/reference/catalog/` who follows it is thrown to `/latest/`,
///   silently, and lands on documentation for a version they are not reading;
/// - `mkdocs build --strict` cannot check it. `validation.links.not_found` and
///   `validation.links.anchors` see a relative Markdown link and never an external
///   URL, so an absolute link to a page that has been renamed is correct-looking
///   and dead. This is the reason Python and CLI links are emitted
///   emitted page-relative *specifically* so every one of them is validated on
///   every build — applied to the other direction of the same problem.
///
/// `page` is the generated page's own repository-relative path, so
/// `docs/reference/catalog.md` yields `../howto/x.md` and `docs/index.md` yields
/// `howto/x.md` from one rule rather than from a per-generator constant.
///
/// Only *this site's* URLs are touched. A `docs.rs` URL — `atune_derive`'s
/// citation of `Space::schema` reaches `docs/reference/space-dsl.md` through
/// [`resolve_reference_links`] — names a page on another host and must stay
/// absolute.
///
/// # Errors
///
/// [`Error::Unclassifiable`] when a site URL is not the target of an inline link,
/// and when `page` is not a Markdown page under `docs/`. Both are fail-closed for
/// the same reason: the rewrite has no valid output. A page-relative target is not
/// a legal autolink — an autolink's contents must be an absolute URI — and is not
/// a link at all in bare prose, so emitting one would publish broken Markdown
/// rather than an unverified link, which is strictly worse than the state being
/// fixed.
pub fn site_links_page_relative(generator: &'static str, page: &str, text: &str) -> Result<String> {
    if !text.contains(SITE_ROOT) {
        return Ok(text.to_owned());
    }
    let prefix = relative_prefix(generator, page)?;

    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(SITE_ROOT) {
        out.push_str(&rest[..at]);
        let after_root = &rest[at + SITE_ROOT.len()..];
        // Any version segment is *found*; only `latest` is rewritten. A match with
        // no `/` after the root is the site's own address rather than a page
        // citation, and is copied through.
        let Some((segment, _)) = site_version_segment(after_root) else {
            out.push_str(SITE_ROOT);
            rest = after_root;
            continue;
        };
        if segment != SITE_VERSION {
            return Err(Error::unclassifiable(
                generator,
                format!(
                    "`{page}` would publish `{SITE_ROOT}{}`, whose version segment is \
                     `{segment}` and not `{SITE_VERSION}`. A doc comment cites the guide \
                     absolutely because `docs.rs` renders the same text, and `{SITE_VERSION}` is \
                     the one alias that exists in every state of the project — before the first \
                     release it aliases `dev`, and after it follows the newest release. \
                     Naming a different version pins prose to another release, and rewriting it \
                     page-relative here would silently retarget \
                     it at whichever version this page is published under. Spell the citation \
                     `{SITE_PAGE_PREFIX}…` in the doc comment it comes from",
                    url_slug(after_root)
                ),
            ));
        }
        let tail = &rest[at + SITE_PAGE_PREFIX.len()..];
        let slug = url_slug(tail);
        if !out.ends_with(INLINE_LINK_OPEN) {
            return Err(Error::unclassifiable(
                generator,
                format!(
                    "`{page}` would publish the site URL `{SITE_PAGE_PREFIX}{slug}` outside a \
                     `[text](url)` link. A page-relative target is not a legal autolink and is \
                     not a link at all in bare prose, so it cannot be rewritten: spell the \
                     citation `[text]({SITE_PAGE_PREFIX}…)` in the doc comment this prose comes \
                     from"
                ),
            ));
        }
        out.push_str(&page_relative(&prefix, slug));
        rest = &tail[slug.len()..];
    }
    out.push_str(rest);
    Ok(out)
}

/// The run of `../` that reaches `docs/` from the directory holding `page`.
///
/// The same computation `docs/_build/macros.py::_relative_prefix` does on the
/// consuming side, from the same premise: a link's prefix is a property of the page
/// being written, not of the generator writing it.
fn relative_prefix(generator: &'static str, page: &str) -> Result<String> {
    let under_docs = page.strip_prefix(DOCS_DIR).filter(|_| is_markdown(page));
    let Some(under_docs) = under_docs else {
        return Err(Error::unclassifiable(
            generator,
            format!(
                "`{page}` carries a `{SITE_PAGE_PREFIX}…` link but is not a Markdown page under \
                 `{DOCS_DIR}`, so there is no page-relative form of it. The generated Python \
                 stubs under `crates/atune_py/python/atune/` are read where a relative site path \
                 means nothing and keep the absolute URL"
            ),
        ));
    };
    Ok("../".repeat(under_docs.matches('/').count()))
}

/// The URL path characters following a site or repository prefix, up to whatever
/// ends the link.
///
/// A Markdown inline link's target ends at `)`; the other delimiters are here so
/// that the *rejected* spellings — an autolink's `>`, a code span's backtick, bare
/// prose's whitespace — are quoted correctly in the failure message rather than
/// swallowing the rest of the paragraph.
///
/// **A `.` cannot be a delimiter, and a trailing one cannot be part of the path.**
/// Inside a path it belongs there — `concepts/storage.md` in the repository form,
/// `trait.Storage.html` in the rustdoc tree — while a `.` *after* the path is the
/// full stop of the sentence that quoted it. So the scan stops only at characters
/// that can do nothing but delimit, and sentence punctuation is trimmed from the
/// end afterwards. Without the trim a bare citation ending a sentence resolved to
/// a page named `storage/.`, which `check-guide-links` then reported as missing:
/// a red on a citation that is correct, and the worst kind, because the obvious
/// repair is to break the link.
///
/// Shared with `check_guide_links` deliberately. The two had drifted to different
/// delimiter sets — one stopped at `,` and the other did not — so the same line
/// meant different things to the rewrite and to the checker that verifies the
/// rewrite, which is the one pair of functions in the tree that must agree.
pub(crate) fn url_slug(tail: &str) -> &str {
    let end = tail
        .find(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    ')' | '(' | '>' | '<' | '[' | ']' | '`' | '"' | '\'' | ',' | ';'
                )
        })
        .unwrap_or(tail.len());
    tail[..end].trim_end_matches(['.', ':', '!', '?'])
}

/// One site URL's path, as a Markdown link target relative to a page at `prefix`.
///
/// `concepts/storage/` becomes `../concepts/storage.md`: mkdocs rewrites the `.md`
/// to the built directory URL, and keeping it is what puts the link under
/// `validation.links.not_found`. An `#anchor` survives, so
/// `validation.links.anchors` gets the other half.
fn page_relative(prefix: &str, slug: &str) -> String {
    let (path, anchor) = match slug.split_once('#') {
        Some((path, anchor)) => (path, format!("#{anchor}")),
        None => (slug, String::new()),
    };
    let path = path.trim_end_matches('/');
    if path.is_empty() {
        // The site root under the version segment is `docs/index.md`.
        return format!("{prefix}index.md{anchor}");
    }
    format!("{prefix}{path}.md{anchor}")
}

/// Does `target` name a Rust item rather than a document?
fn is_item_path(target: &str) -> bool {
    !target.is_empty()
        && !target.contains('/')
        && !target.contains(' ')
        && target
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '.'))
}

#[cfg(test)]
mod tests {
    use super::SITE_PAGE_PREFIX;
    use crate::generators::api_links::yaml;

    /// The site's address is written down twice, and this is what keeps the two
    /// honest.
    ///
    /// [`SITE_PAGE_PREFIX`] holds it as a literal, because the rewrite and
    /// `check-guide-links` match against it; `docs/api_links.yml`'s
    /// `policy.site_base` holds it as data read from `mkdocs.yml`. Two
    /// copies of one fact could drift, so rather
    /// than derive one from the other at every call site — the const is matched
    /// in hot paths — the invariant is asserted once, here. A domain change that
    /// touches `mkdocs.yml` and not this const is a failed test, not a silently
    /// wrong published link.
    #[test]
    fn the_page_prefix_is_the_maps_site_base_plus_the_latest_alias() {
        let base = yaml::site_base().expect("mkdocs.yml carries a site_url");
        assert_eq!(SITE_PAGE_PREFIX, format!("{base}latest/"));
    }

    #[test]
    fn a_section_heading_is_demoted_but_a_fenced_hash_is_not() {
        let body = "## sub\n\n```toml\n## not a heading\n```\n";
        assert_eq!(
            super::demote_headings(body),
            "#### sub\n\n```toml\n## not a heading\n```"
        );
    }

    #[test]
    fn sections_split_on_top_level_headings_only() {
        let lines: Vec<String> = "intro\n# One\na\n## Deeper\nb\n# Two\nc"
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        let split = super::sections(&lines);
        let [one, two] = split.as_slice() else {
            panic!("expected two sections, got: {split:?}");
        };
        assert_eq!(one.0, "One");
        assert!(one.1.contains("## Deeper"), "{:?}", one.1);
        assert_eq!(two.0, "Two");
    }

    #[test]
    fn paragraphs_keep_blank_lines_and_drop_soft_wrapping() {
        let text = "first line\nwrapped on\n\nsecond\nparagraph\n";
        assert_eq!(
            super::paragraphs(text),
            vec!["first line wrapped on", "second paragraph"]
        );
    }

    #[test]
    fn one_line_collapses_every_run_of_whitespace() {
        assert_eq!(super::one_line("  a \n\t b  "), "a b");
        assert_eq!(super::one_line("\n\n"), "");
    }

    #[test]
    fn code_span_widens_the_fence_past_the_longest_run_inside() {
        assert_eq!(super::code_span("plain"), "`plain`");
        assert_eq!(
            super::code_span("unknown parameter `{0}`"),
            "`` unknown parameter `{0}` ``"
        );
        assert_eq!(super::code_span("a `b` c"), "``a `b` c``");
        assert_eq!(super::code_span("``double``"), "``` ``double`` ```");
    }

    #[test]
    fn intra_doc_links_become_code_spans() {
        let text = "see [`TrialCtx::report`](crate::objective::TrialCtx::report) and [`Result`]";
        assert_eq!(
            super::strip_intra_doc_links("test", text).unwrap(),
            "see `TrialCtx::report` and `Result`"
        );
    }

    #[test]
    fn an_ordinary_relative_link_is_not_a_path_link() {
        let text = "see [the guide](tutorial/install.md) and [a section](#anchor)";
        assert_eq!(super::strip_intra_doc_links("probe", text).unwrap(), text);
    }

    #[test]
    fn a_real_url_survives() {
        let text = "see [`the paper`](https://example.org/a.pdf) for the derivation";
        assert_eq!(super::strip_intra_doc_links("test", text).unwrap(), text);
    }

    #[test]
    fn prose_brackets_are_left_alone() {
        let text = "the value [as recorded] is kept";
        assert_eq!(super::strip_intra_doc_links("test", text).unwrap(), text);
    }

    #[test]
    fn an_unclassifiable_target_fails_closed() {
        let text = "see [`this`](../relative/page.md) instead";
        let error = super::strip_intra_doc_links("test", text).unwrap_err();
        assert!(error.to_string().contains("neither a URL nor"), "{error}");
    }

    #[test]
    fn a_prose_labelled_item_link_keeps_its_words() {
        // rustdoc's other spelling, which `space::dsl`'s grammar documentation
        // uses: the words are the sentence and the Rust path behind them means
        // nothing on a static site, so the words survive and the target goes.
        let text = "a bare integer is [single-valued](Distribution::is_single_valued) and pinned";
        assert_eq!(
            super::strip_intra_doc_links("test", text).unwrap(),
            "a bare integer is single-valued and pinned"
        );
    }

    #[test]
    fn an_attribute_spelling_full_of_brackets_survives_verbatim() {
        // `atune_derive`'s attribute table is prose full of
        // `#[space(choices = [A, B])]`: bracketed, unbalanced, and not a link.
        // The rewrite must not touch a byte of it.
        let text = "write `#[space(choices = [Enum::A, Enum::B])]`, never `#[space(foo = 1)]`";
        assert_eq!(super::strip_intra_doc_links("test", text).unwrap(), text);
    }

    #[test]
    fn a_reference_definition_is_inlined_and_removed() {
        let text = "see [`Space`] for the trait\n\n[`Space`]: https://docs.rs/atune";
        assert_eq!(
            super::resolve_reference_links(text),
            "see [`Space`](https://docs.rs/atune) for the trait\n"
        );
    }

    #[test]
    fn a_reference_definition_naming_an_item_leaves_a_shortcut() {
        // The definition line goes; the shortcut stays for the link rewrite to
        // turn into a code span, because there is no URL to point it at.
        let text = "replay reads it where [`MemStorage`] would\n\n[`MemStorage`]: \
                    crate::storage::MemStorage";
        let resolved = super::resolve_reference_links(text);
        assert_eq!(resolved, "replay reads it where [`MemStorage`] would\n");
        assert_eq!(
            super::strip_intra_doc_links("test", &resolved).unwrap(),
            "replay reads it where `MemStorage` would\n"
        );
    }

    #[test]
    fn explicit_link_targets_include_markdown_links_but_ignore_code() {
        let text = "[inline](../docs/guide.md#start)\n\
                    [reference][guide]\n\n\
                    [guide]: <../docs/reference.md> \"Guide title\"\n\n\
                    `[example](../docs/example.md)`\n\
                    ```text\n[code](../docs/code.md)\n```";
        assert_eq!(
            super::explicit_link_targets(text),
            ["../docs/guide.md#start", "../docs/reference.md"]
        );
    }

    #[test]
    fn explicit_link_targets_resolve_reference_spacing_shortcuts_and_escapes() {
        let text = "[full][guide] [spaced] [guide] [tabbed]\t[guide] [shortcut], [collapsed][]\n\
                    \\[escaped][guide] ` [code][guide] `\n\
                    ```md\n[fenced][guide]\n```\n\
                    [guide]: https://example.org/guide\n\
                    [shortcut]: https://example.org/shortcut\n\
                    [collapsed]: https://example.org/collapsed\n\
                    [café][guide]";
        assert_eq!(
            super::explicit_link_targets(text),
            [
                "https://example.org/guide",
                "https://example.org/guide",
                "https://example.org/guide",
                "https://example.org/shortcut",
                "https://example.org/collapsed",
                "https://example.org/guide",
            ]
        );
    }

    #[test]
    fn a_definition_shaped_line_inside_a_fence_is_left_alone() {
        let text = "```toml\n[deps]: not-a-definition\n```";
        assert_eq!(super::resolve_reference_links(text), text);
    }

    #[test]
    fn a_fenced_shortcut_is_not_rewritten_by_a_definition_outside_the_fence() {
        // Once, the definition line was read only outside the fence but the
        // shortcut was replaced everywhere, so code quoting `[`Space`]` was
        // published with a URL spliced into it.
        let text = "see [`Space`]\n\n```rust\nlet x = [`Space`];\n```\n\n[`Space`]: \
                    https://docs.rs/atune";
        assert_eq!(
            super::resolve_reference_links(text),
            "see [`Space`](https://docs.rs/atune)\n\n```rust\nlet x = [`Space`];\n```\n"
        );
    }

    #[test]
    fn a_fenced_intra_doc_link_is_left_as_written() {
        // Code inside a fence that is shaped like an intra-doc link is code: it is
        // neither rewritten nor refused by the surviving-link guard.
        let text = "see [`Space`](crate::Space)\n```text\n[`Space`](crate::Space) and [x](a::b)\n```\n\
                    then [`Study`](crate::Study)";
        assert_eq!(
            super::strip_intra_doc_links("test", text).unwrap(),
            "see `Space`\n```text\n[`Space`](crate::Space) and [x](a::b)\n```\nthen `Study`"
        );
    }

    #[test]
    fn fence_runs_concatenate_back_to_the_text() {
        for text in [
            "",
            "plain",
            "a\n```\ncode\n```\nb",
            "```\nunclosed\n",
            "  ```toml\nx\n  ```\n```\n```\n",
        ] {
            let runs = super::fence_runs(text);
            assert_eq!(runs.iter().map(|(_, run)| *run).collect::<String>(), text);
        }
        assert_eq!(
            super::fence_runs("a\n```\ncode\n```\nb"),
            vec![(false, "a\n"), (true, "```\ncode\n```\n"), (false, "b")]
        );
    }

    #[test]
    fn fences_follow_commonmark_markers_and_indentation() {
        // Indented four spaces: indented code, so the prose after it is still
        // prose and its heading is still demoted.
        assert_eq!(
            super::fence_runs("    ```\nprose\n"),
            vec![(false, "    ```\nprose\n")]
        );
        assert_eq!(
            super::demote_headings("    ```\n## Heading"),
            "    ```\n#### Heading"
        );
        // Tilde fences, and a longer fence that a shorter run does not close.
        assert_eq!(
            super::fence_runs("~~~\n## code\n~~~\nafter\n"),
            vec![(true, "~~~\n## code\n~~~\n"), (false, "after\n")]
        );
        assert_eq!(
            super::fence_runs("````md\n```\ninner\n```\n````\nafter"),
            vec![(true, "````md\n```\ninner\n```\n````\n"), (false, "after")]
        );
        // A closing fence carries no info string, and backticks cannot close a
        // tilde fence; an inline triple-backtick span opens nothing.
        assert_eq!(
            super::fence_runs("```\n```rust\n~~~\n```\nafter"),
            vec![(true, "```\n```rust\n~~~\n```\n"), (false, "after")]
        );
        assert_eq!(
            super::fence_runs("```a``` b\n"),
            vec![(false, "```a``` b\n")]
        );
    }

    #[test]
    fn a_site_url_becomes_page_relative_from_the_pages_own_depth() {
        let text = format!(
            "the guide's [PBT run]({SITE_PAGE_PREFIX}howto/population-based-training/) does it"
        );
        assert_eq!(
            super::site_links_page_relative("t", "docs/reference/catalog.md", &text).unwrap(),
            "the guide's [PBT run](../howto/population-based-training.md) does it"
        );
        // A page one directory deeper, and the landing page, from the same rule.
        assert_eq!(
            super::site_links_page_relative("t", "docs/index.md", &text).unwrap(),
            "the guide's [PBT run](howto/population-based-training.md) does it"
        );
        assert_eq!(
            super::site_links_page_relative("t", "docs/a/b/c.md", &text).unwrap(),
            "the guide's [PBT run](../../howto/population-based-training.md) does it"
        );
    }

    #[test]
    fn every_site_url_on_a_page_is_rewritten_not_only_the_first() {
        let text = format!(
            "[a]({SITE_PAGE_PREFIX}concepts/storage/) and [b]({SITE_PAGE_PREFIX}concepts/determinism/)."
        );
        assert_eq!(
            super::site_links_page_relative("t", "docs/reference/errors.md", &text).unwrap(),
            "[a](../concepts/storage.md) and [b](../concepts/determinism.md)."
        );
    }

    #[test]
    fn a_docs_rs_url_is_left_absolute() {
        // The link policy covers *this site's* pages. `atune_derive`'s `Space::schema`
        // link reaches `docs/reference/space-dsl.md` through the reference-link
        // resolver, names another host, and must survive untouched.
        let text = "from [`Space::schema`](https://docs.rs/atune/latest/atune/trait.Space.html#tymethod.schema), because";
        assert_eq!(
            super::site_links_page_relative("t", "docs/reference/space-dsl.md", text).unwrap(),
            text
        );
    }

    #[test]
    fn an_anchor_survives_the_rewrite() {
        let text = format!("see [seeding]({SITE_PAGE_PREFIX}concepts/determinism/#seeding)");
        assert_eq!(
            super::site_links_page_relative("t", "docs/reference/cli.md", &text).unwrap(),
            "see [seeding](../concepts/determinism.md#seeding)"
        );
    }

    #[test]
    fn the_version_root_resolves_to_the_landing_page() {
        let text = format!("[atune]({SITE_PAGE_PREFIX})");
        assert_eq!(
            super::site_links_page_relative("t", "docs/reference/cli.md", &text).unwrap(),
            "[atune](../index.md)"
        );
    }

    #[test]
    fn prose_with_no_site_url_is_returned_unchanged_even_off_the_site() {
        // The early return matters: the Python stubs under
        // `crates/atune_py/python/atune/` are generated files outside `docs/`,
        // and they must not fail merely for existing.
        let text = "no links here";
        assert_eq!(
            super::site_links_page_relative("t", "crates/atune_py/python/atune/__init__.pyi", text)
                .unwrap(),
            text
        );
    }

    #[test]
    fn an_autolink_fails_closed_rather_than_publishing_broken_markdown() {
        // CommonMark requires an absolute URI inside `<…>`, so `<../howto/x.md>` is
        // not a link at all — it renders as literal angle brackets. The fix belongs
        // in the doc comment, and the message says so.
        let text = format!("See <{SITE_PAGE_PREFIX}howto/resume-and-scale/>");
        let error =
            super::site_links_page_relative("cli", "docs/reference/cli.md", &text).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("outside a `[text](url)` link"),
            "{message}"
        );
        assert!(message.contains("howto/resume-and-scale/"), "{message}");
        assert!(message.contains("docs/reference/cli.md"), "{message}");
    }

    #[test]
    fn a_bare_url_in_prose_fails_closed_too() {
        let text = format!("See {SITE_PAGE_PREFIX}concepts/storage/ for the backends");
        let error =
            super::site_links_page_relative("t", "docs/reference/catalog.md", &text).unwrap_err();
        assert!(
            error.to_string().contains("outside a `[text](url)` link"),
            "{error}"
        );
    }

    #[test]
    fn a_site_url_on_a_page_outside_docs_fails_closed() {
        let text = format!("[a]({SITE_PAGE_PREFIX}concepts/storage/)");
        let error = super::site_links_page_relative(
            "pystub-init",
            "crates/atune_py/python/atune/__init__.pyi",
            &text,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("not a Markdown page under `docs/`"),
            "{error}"
        );
    }

    #[test]
    fn the_rewrite_is_idempotent() {
        let text = format!("[a]({SITE_PAGE_PREFIX}concepts/storage/)");
        let once =
            super::site_links_page_relative("t", "docs/reference/catalog.md", &text).unwrap();
        let twice =
            super::site_links_page_relative("t", "docs/reference/catalog.md", &once).unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn the_rewrite_refuses_a_version_segment_that_is_not_latest() {
        // Once, the rewrite matched the whole `…/latest/` literal, so a citation
        // of any other segment was not a site URL to it — copied onto the generated
        // page verbatim, where a reader of a different version follows it out of the
        // documentation they are reading. It is *found* now, and refused rather than
        // rewritten: making `…/0.1.0/concepts/storage/` page-relative would silently
        // retarget it at whichever version the page is published under, which is a
        // different sentence from the one the author wrote.
        for segment in ["dev", "0.1.0"] {
            let text = format!("[a]({}{segment}/concepts/storage/)", super::SITE_ROOT);
            let error = super::site_links_page_relative("t", "docs/reference/catalog.md", &text)
                .unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains(&format!("is `{segment}` and not `latest`")),
                "{message}"
            );
            assert!(message.contains("docs/reference/catalog.md"), "{message}");
        }
        // The site's own address carries no segment and is left alone.
        let bare = format!("the site is at <{}>", super::SITE_ROOT);
        assert_eq!(
            super::site_links_page_relative("t", "docs/index.md", &bare).unwrap(),
            bare
        );
    }

    #[test]
    fn a_slug_keeps_a_dot_inside_the_path_and_drops_one_after_it() {
        // Shared with `check_guide_links`, which had drifted to a different
        // delimiter set: one stopped at `,` and the other did not, so the same line
        // meant different things to the rewrite and to the checker that verifies the
        // rewrite. And neither trimmed a trailing full stop, which turned a correct
        // bare citation into a page named `storage/.`.
        assert_eq!(
            super::url_slug("concepts/storage/) and"),
            "concepts/storage/"
        );
        assert_eq!(super::url_slug("concepts/storage/."), "concepts/storage/");
        assert_eq!(
            super::url_slug("concepts/storage/, then"),
            "concepts/storage/"
        );
        assert_eq!(
            super::url_slug("concepts/storage/; then"),
            "concepts/storage/"
        );
        assert_eq!(super::url_slug("concepts/storage/'"), "concepts/storage/");
        assert_eq!(super::url_slug("concepts/storage/> "), "concepts/storage/");
        // A `.` inside the path belongs to it, in both forms that carry one.
        assert_eq!(
            super::url_slug("concepts/storage.md)"),
            "concepts/storage.md"
        );
        assert_eq!(
            super::url_slug("api/rust/atune/trait.Storage.html "),
            "api/rust/atune/trait.Storage.html"
        );
        // An anchor survives; `page_source` is what drops it, and only it.
        assert_eq!(
            super::url_slug("concepts/determinism/#seeding)"),
            "concepts/determinism/#seeding"
        );
    }

    #[test]
    fn the_prefix_matches_what_mkdocs_publishes() {
        // The one fact the whole rule rests on, spelled out so a change to
        // `mkdocs.yml`'s `site_url` cannot leave this constant behind silently.
        assert!(SITE_PAGE_PREFIX.starts_with("https://andrejorsula.github.io/atune/"));
        assert!(SITE_PAGE_PREFIX.ends_with("/latest/"));
    }

    #[test]
    fn a_multibyte_neighbourhood_does_not_split_a_character() {
        // The failure message quotes the text around the offending link, and this
        // prose is full of em dashes. Sweeping the padding walks a multi-byte
        // character across the quote's cut-off, which a byte slice would panic on.
        // The target is path-shaped *and* has a slash in it, so it is neither an
        // item path nor a URL and survives the rewrite for the guard to catch.
        for padding in 20..60 {
            let text = format!("[the item](../crate::a::b){}—tail", "-".repeat(padding));
            let error = super::strip_intra_doc_links("test", &text).unwrap_err();
            assert!(
                error.to_string().contains("survived the rewrite"),
                "{error}"
            );
        }
    }
}
