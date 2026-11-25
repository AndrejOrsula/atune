//! `cargo dev check-api-links` — every link in the map resolves to a real page.
//!
//! # Why this is a separate command
//!
//! The `api-links` generator is fail-closed about the *code*: it refuses to emit
//! a page path for a symbol whose kind it cannot determine, and
//! `generate-all --mode check` fails on drift. Neither of those can tell whether
//! the paths it emits **exist**, because knowing that needs two build artefacts
//! the fast per-push gate does not have — a rustdoc tree and a built site.
//!
//! The generator's module docs say its URL rules were "measured against
//! `cargo doc --workspace --all-features --no-deps`". That was true when it was
//! written and is a claim in a comment thereafter. This command is the same
//! measurement, run on every build of the docs job.
//!
//! # The three checks
//!
//! 1. **Forward, Rust.** Every `rust:` value names a file in the rustdoc tree.
//! 2. **Reverse, Rust.** Every item page in the *facade's* subtree of that tree is
//!    claimed by some `rust:` value. This is the direction that finds a symbol the
//!    guide can never link to.
//! 3. **Anchors, Python and CLI.** Every `python:`/`cli:` target's anchor appears
//!    as an `id="…"` on the page it names. `mkdocs build --strict` validates only
//!    the anchors a page actually *names*, so two dead ones sat in the map until
//!    this check found them.
//!
//! # Fail-closed on a missing input
//!
//! A missing rustdoc tree or a missing `site/` is an **error**, never a skipped
//! check. Four earlier defects were checks that passed because they had nothing
//! to look at, and a green `check-api-links` that ran none of its checks would be
//! the fifth.
//!
//! # What this command does *not* check
//!
//! It never reads `docs/api_links.yml`. It calls [`api_links::map`] and checks the
//! values the generator *would* write — so a hand-edited map is invisible here, and
//! a bite test that corrupts the file produces no failure at all (measured). That
//! is deliberate, and it is sound only as a **pair**: `generate-all --mode check`
//! is what proves the file equals `map()`'s output, and this command is what proves
//! `map()`'s output resolves. Run one without the other and a hand-edited map slips
//! through — which is why `.github/workflows/docs.yml` runs both in the same job.
//!
//! The alternative, parsing the YAML back, was rejected: it adds a parser to a tool
//! that has deliberately avoided one, and it lets the checker and the generator
//! drift apart in their reading of the same bytes, which is the failure the map
//! exists to prevent one level up.

use crate::error::{Error, Result};
use crate::generated_doc;
use crate::generators::api_links;
use crate::generators::api_links::ApiMap;
use core::result;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::{env, fs, io};

/// This command's name, for fail-closed error messages.
const CHECKER: &str = "check-api-links";

/// The crate whose rustdoc subtree the reverse check covers.
///
/// The facade, and only the facade. The map's Rust half is the facade's own
/// re-export lists, so it is the one crate whose coverage is answerable: demanding
/// that every page of `atune_core`'s tree be claimed would demand a map of a crate
/// the guide deliberately does not document symbol by symbol (each API
/// reference stays in its idiomatic home).
const FACADE_TREE: &str = "atune";

/// Where the built site is, relative to the repository root.
const SITE_DIR: &str = "site";

/// The command that writes the rustdoc tree, named in the message when it is
/// absent.
const DOC_COMMAND: &str = "cargo doc --workspace --all-features --no-deps";

/// The command that writes the site, likewise.
const SITE_COMMAND: &str = "uv run --with-requirements docs/requirements.txt mkdocs build --strict (with the wheel \
     installed)";

/// Rustdoc's own file naming, by item kind. A file matching none of these is
/// machinery — `all.html`, `sidebar-items.js`, `static.files/` — and is not a
/// symbol's page.
const ITEM_PREFIXES: [&str; 13] = [
    "struct.",
    "enum.",
    "union.",
    "trait.",
    "traitalias.",
    "type.",
    "fn.",
    "constant.",
    "static.",
    "macro.",
    "attr.",
    "derive.",
    "primitive.",
];

/// The one Cargo metadata field needed to find rustdoc output.
#[derive(Debug, PartialEq, Eq)]
struct CargoMetadata {
    target_directory: PathBuf,
}

/// Runs the three checks, reporting every failure rather than the first.
///
/// # Errors
///
/// One [`Error`] per broken link, plus one per missing input. Collected rather
/// than short-circuited: a developer who has just moved a module wants the whole
/// list, and a checker that stops at the first makes the second look like a new
/// regression next time.
pub fn check(
    doc_dir: Option<PathBuf>,
    site_dir: Option<PathBuf>,
) -> result::Result<(), Vec<Error>> {
    let map = api_links::map().map_err(|error| vec![error])?;
    let doc = match doc_dir.map_or_else(rustdoc_tree, Ok) {
        Ok(doc) => doc,
        Err(error) => return Err(vec![error]),
    };
    let site = site_dir.unwrap_or_else(|| generated_doc::repo_root().join(SITE_DIR));

    let mut failures = Vec::new();
    if let Err(error) = require_dir(&doc, "the rustdoc tree", DOC_COMMAND) {
        failures.push(error);
    } else {
        failures.extend(check_rust_forward(&map, &doc));
        failures.extend(check_rust_reverse(&map, &doc));
    }
    if let Err(error) = require_dir(&site, "the built site", SITE_COMMAND) {
        failures.push(error);
    } else {
        failures.extend(check_anchors(&map, &site));
    }

    if failures.is_empty() {
        let pages = map.rust.len() + map.python.len() + map.cli.len();
        println!("{pages} api-link target(s) resolve to a page that exists");
        return Ok(());
    }
    Err(failures)
}

/// The rustdoc output directory, read from cargo rather than assumed.
///
/// `target/doc` is wrong on this workspace: `CARGO_TARGET_DIR` points elsewhere,
/// which is the same trap an early sketch of the docs workflow's copy step fell
/// into, where `cp -r $CARGO_TARGET_DIR/doc` read `cp -r /doc` because the
/// variable was never exported.
fn rustdoc_tree() -> Result<PathBuf> {
    let output = Command::new(cargo())
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(generated_doc::repo_root())
        .output()
        .map_err(|io| Error::io(Path::new("cargo metadata"), io))?;
    if !output.status.success() {
        return Err(cargo_metadata_failed(&output));
    }
    Ok(parse_cargo_metadata(&output.stdout)?
        .target_directory
        .join("doc"))
}

/// Decodes the metadata shape this checker consumes.
///
/// Cargo emits a large document, but the target directory is the only field
/// whose value this command needs. Parsing the complete JSON value first is
/// important: a target path can contain quotes, backslashes, spaces and Unicode,
/// all of which must be decoded according to JSON's rules rather than by string
/// splitting.
fn parse_cargo_metadata(bytes: &[u8]) -> Result<CargoMetadata> {
    let document: serde_json::Value = serde_json::from_slice(bytes).map_err(|error| {
        unclassifiable(format!(
            "`cargo metadata` returned invalid JSON: {error}; pass --doc-dir to say where the \
             rustdoc tree is"
        ))
    })?;
    let object = document.as_object().ok_or_else(|| {
        unclassifiable(
            "`cargo metadata` returned JSON that is not an object; pass --doc-dir to say where \
             the rustdoc tree is"
                .to_owned(),
        )
    })?;
    let target = object.get("target_directory").ok_or_else(|| {
        unclassifiable(
            "`cargo metadata` returned no `target_directory`; pass --doc-dir to say where the \
             rustdoc tree is"
                .to_owned(),
        )
    })?;
    let target_directory = target.as_str().ok_or_else(|| {
        unclassifiable(
            "`cargo metadata` field `target_directory` is not a string; pass --doc-dir to say \
             where the rustdoc tree is"
                .to_owned(),
        )
    })?;
    if target_directory.is_empty() {
        return Err(unclassifiable(
            "`cargo metadata` field `target_directory` is empty; pass --doc-dir to say where \
             the rustdoc tree is"
                .to_owned(),
        ));
    }
    Ok(CargoMetadata {
        target_directory: PathBuf::from(target_directory),
    })
}

/// Reports a failed metadata command without discarding Cargo's diagnostics.
fn cargo_metadata_failed(output: &Output) -> Error {
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    let diagnostics = diagnostics.trim();
    let diagnostics = if diagnostics.is_empty() {
        "no diagnostics on stderr".to_owned()
    } else {
        format!("stderr: {diagnostics}")
    };
    unclassifiable(format!(
        "`cargo metadata` failed with {} ({diagnostics}), so the rustdoc tree's location is \
         unknown; pass --doc-dir to say where it is",
        output.status
    ))
}

/// The cargo that invoked this tool, so a non-default toolchain stays consistent.
fn cargo() -> String {
    env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned())
}

/// Fails when an input this command reads has not been built.
fn require_dir(path: &Path, what: &str, command: &str) -> Result<()> {
    if path.is_dir() {
        return Ok(());
    }
    Err(unclassifiable(format!(
        "{what} is not at {}, so its half of this check cannot run. Build it first:\n         \
         {command}\nA missing input is an error rather than a skipped check: a green run that \
         checked nothing is worse than a red one",
        path.display()
    )))
}

/// Every `rust:` value names a file that exists.
fn check_rust_forward(map: &ApiMap, doc: &Path) -> Vec<Error> {
    map.rust
        .iter()
        .filter(|(_, path)| !doc.join(path).is_file())
        .map(|(symbol, path)| {
            unclassifiable(format!(
                "`{symbol}` maps to `{path}`, which is not a file in the rustdoc tree at {}. \
                 Either the symbol moved and the generator's page rule needs teaching, or the \
                 tree is stale — rebuild it with `{DOC_COMMAND}`",
                doc.display()
            ))
        })
        .collect()
}

/// Every item page in the facade's subtree is claimed by some `rust:` value.
fn check_rust_reverse(map: &ApiMap, doc: &Path) -> Vec<Error> {
    check_rust_reverse_with(map, doc, &FsPageTree)
}

fn check_rust_reverse_with(map: &ApiMap, doc: &Path, tree: &impl PageTree) -> Vec<Error> {
    let claimed: BTreeSet<&str> = map.rust.values().map(String::as_str).collect();
    let mut unclaimed: Vec<String> = Vec::new();
    if let Err(error) = collect_pages_with(tree, &doc.join(FACADE_TREE), doc, &mut unclaimed) {
        return vec![error];
    }
    unclaimed.sort();
    unclaimed
        .into_iter()
        .filter(|page| !claimed.contains(page.as_str()))
        .map(|page| {
            unclassifiable(format!(
                "the rustdoc tree has `{page}` and no map key resolves to it, so no page on this \
                 site can link to that symbol. Teach the generator to walk it"
            ))
        })
        .collect()
}

/// Every rustdoc item-or-module page under `directory`, as a tree-relative path.
///
/// A directory **with no `index.html`** is skipped whole, and that one line is what
/// makes the reverse check answerable at all. Measured against
/// `cargo doc --workspace --all-features --no-deps`: rustdoc writes a module's
/// `index.html` only when a public path reaches the module, but it still writes the
/// *item* pages of a **private** module at their declaration site — so
/// `atune/gp/kernel/struct.Matern52.html` exists while `atune::gp::kernel` does
/// not resolve, and the page a reader actually reaches is the inlined
/// `atune/gp/struct.Matern52.html`. Sixteen of `atune/gp`'s pages, and every one
/// under `atune/open_storage/`, `atune/carbs/acquisition/`, `atune/gp/logei/`
/// and `atune/gp/mle/`, are that artefact. Demanding a key for
/// them would demand a key for a path nobody can write.
#[cfg(test)]
fn collect_pages(directory: &Path, doc: &Path, into: &mut Vec<String>) -> Result<()> {
    collect_pages_with(&FsPageTree, directory, doc, into)
}

trait PageTree {
    type Entries: Iterator<Item = io::Result<PathBuf>>;

    fn read_dir(&self, path: &Path) -> io::Result<Self::Entries>;
    fn is_dir(&self, path: &Path) -> io::Result<bool>;
    fn has_index(&self, path: &Path) -> io::Result<bool>;
}

struct FsPageTree;

impl PageTree for FsPageTree {
    type Entries = Box<dyn Iterator<Item = io::Result<PathBuf>>>;

    fn read_dir(&self, path: &Path) -> io::Result<Self::Entries> {
        fs::read_dir(path).map(|entries| {
            Box::new(entries.map(|entry| entry.map(|entry| entry.path()))) as Self::Entries
        })
    }

    fn is_dir(&self, path: &Path) -> io::Result<bool> {
        fs::metadata(path).map(|metadata| metadata.is_dir())
    }

    fn has_index(&self, path: &Path) -> io::Result<bool> {
        let index = path.join("index.html");
        match fs::symlink_metadata(&index) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                let metadata = fs::metadata(&index)?;
                index_is_file(&index, &metadata)
            }
            Ok(metadata) => index_is_file(&index, &metadata),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }
    }
}

fn index_is_file(path: &Path, metadata: &Metadata) -> io::Result<bool> {
    if metadata.is_file() {
        Ok(true)
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} exists but is not a file", path.display()),
        ))
    }
}

fn collect_pages_with(
    tree: &impl PageTree,
    directory: &Path,
    doc: &Path,
    into: &mut Vec<String>,
) -> Result<()> {
    let facade_root = doc.join(FACADE_TREE);
    let mut pending = vec![directory.to_path_buf()];
    while let Some(directory) = pending.pop() {
        if directory != facade_root
            && !tree
                .has_index(&directory)
                .map_err(|error| page_tree_error(&directory.join("index.html"), error))?
        {
            continue;
        }
        let entries = tree
            .read_dir(&directory)
            .map_err(|error| page_tree_error(&directory, error))?;
        for entry in entries {
            let path = entry.map_err(|error| page_tree_error(&directory, error))?;
            collect_page_entry(tree, path, doc, &mut pending, into)?;
        }
    }
    Ok(())
}

fn collect_page_entry(
    tree: &impl PageTree,
    path: PathBuf,
    doc: &Path,
    pending: &mut Vec<PathBuf>,
    into: &mut Vec<String>,
) -> Result<()> {
    if tree
        .is_dir(&path)
        .map_err(|error| page_tree_error(&path, error))?
    {
        pending.push(path);
        return Ok(());
    }
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(());
    };
    let is_html = path
        .extension()
        .is_some_and(|extension| extension == "html");
    let is_page = is_html
        && (name == "index.html" || ITEM_PREFIXES.iter().any(|kind| name.starts_with(kind)));
    if is_page && let Ok(relative) = path.strip_prefix(doc) {
        into.push(relative.to_string_lossy().replace('\\', "/"));
    }
    Ok(())
}

fn page_tree_error(path: &Path, error: io::Error) -> Error {
    Error::io(
        Path::new(&format!(
            "reading rustdoc tree at {} (built by `{DOC_COMMAND}`)",
            path.display()
        )),
        error,
    )
}

/*
 * The checker consumes HTML emitted by MkDocs and mkdocstrings. This small
 * scanner recognizes the HTML attribute subset those tools emit without
 * treating comments, script text, or attribute values as markup.
 */
fn html_identifiers(text: &str) -> BTreeSet<String> {
    let mut identifiers = BTreeSet::new();
    let mut cursor = 0;
    while cursor < text.len() {
        cursor = scan_html_identifier(text, cursor, &mut identifiers);
    }
    identifiers
}

fn scan_html_identifier(text: &str, cursor: usize, identifiers: &mut BTreeSet<String>) -> usize {
    let bytes = text.as_bytes();
    if bytes[cursor..].starts_with(b"<!--") {
        return find_bytes(bytes, cursor + 4, b"-->").map_or(bytes.len(), |end| end + 3);
    }
    if bytes[cursor] != b'<' {
        return cursor + 1;
    }
    let Some((end, name, is_end, id)) = parse_html_tag(text, cursor) else {
        return recover_html_tag(bytes, cursor);
    };
    if let Some(id) = id {
        identifiers.insert(id);
    }
    advance_html_tag(bytes, end, name, is_end)
}

fn recover_html_tag(bytes: &[u8], cursor: usize) -> usize {
    if looks_like_html_tag(bytes, cursor) {
        find_markup_tag_end(bytes, cursor + 1).map_or(bytes.len(), |end| end + 1)
    } else {
        cursor + 1
    }
}

fn advance_html_tag(bytes: &[u8], end: usize, name: &str, is_end: bool) -> usize {
    let cursor = end + 1;
    if !is_end && name.eq_ignore_ascii_case("plaintext") {
        bytes.len()
    } else if !is_end && is_raw_text_element(name) {
        find_raw_text_end(bytes, cursor, name).unwrap_or(bytes.len())
    } else {
        cursor
    }
}

fn parse_html_tag(text: &str, start: usize) -> Option<(usize, &str, bool, Option<String>)> {
    let bytes = text.as_bytes();
    let mut cursor = start.checked_add(1)?;
    let is_end = bytes.get(cursor) == Some(&b'/');
    if is_end {
        cursor += 1;
    }
    let name_start = cursor;
    while bytes.get(cursor).is_some_and(u8::is_ascii_alphanumeric)
        || bytes.get(cursor) == Some(&b'-')
    {
        cursor += 1;
    }
    if cursor == name_start {
        return None;
    }
    let name = &text[name_start..cursor];
    if is_end {
        return find_tag_close(bytes, cursor).map(|end| (end, name, true, None));
    }

    parse_html_start_tag(text, cursor, name)
}

fn parse_html_start_tag<'a>(
    text: &'a str,
    mut cursor: usize,
    name: &'a str,
) -> Option<(usize, &'a str, bool, Option<String>)> {
    let bytes = text.as_bytes();
    let mut id = None;
    let mut id_seen = false;
    loop {
        skip_html_space(bytes, &mut cursor);
        match bytes.get(cursor) {
            Some(b'>') => return Some((cursor, name, false, id)),
            None => return None,
            Some(b'/') => {
                cursor += 1;
            }
            _ => {
                let (is_id, value) = parse_html_attribute(text, &mut cursor);
                if is_id && !id_seen {
                    id_seen = true;
                    id = value;
                }
            }
        }
    }
}

fn parse_html_attribute(text: &str, cursor: &mut usize) -> (bool, Option<String>) {
    let bytes = text.as_bytes();
    let attr_start = *cursor;
    while bytes
        .get(*cursor)
        .is_some_and(|byte| !byte.is_ascii_whitespace() && !matches!(*byte, b'=' | b'>' | b'/'))
    {
        *cursor += 1;
    }
    if *cursor == attr_start {
        *cursor += 1;
        return (false, None);
    }
    let is_id = text[attr_start..*cursor].eq_ignore_ascii_case("id");
    skip_html_space(bytes, cursor);
    let value = if bytes.get(*cursor) == Some(&b'=') {
        *cursor += 1;
        skip_html_space(bytes, cursor);
        parse_html_attribute_value(text, cursor)
    } else {
        None
    };
    (is_id, value)
}

fn parse_html_attribute_value(text: &str, cursor: &mut usize) -> Option<String> {
    let bytes = text.as_bytes();
    match bytes.get(*cursor) {
        Some(b'\"' | b'\'') => {
            let quote = bytes[*cursor];
            *cursor += 1;
            let start = *cursor;
            while bytes.get(*cursor) != Some(&quote) {
                *cursor = cursor.checked_add(1)?;
                if *cursor >= bytes.len() {
                    return None;
                }
            }
            let value = text[start..*cursor].to_owned();
            *cursor += 1;
            Some(value)
        }
        Some(_) => {
            let start = *cursor;
            while bytes
                .get(*cursor)
                .is_some_and(|byte| !byte.is_ascii_whitespace() && !matches!(*byte, b'>'))
            {
                *cursor += 1;
            }
            (start < *cursor).then(|| text[start..*cursor].to_owned())
        }
        None => None,
    }
}

fn skip_html_space(bytes: &[u8], cursor: &mut usize) {
    while bytes.get(*cursor).is_some_and(u8::is_ascii_whitespace) {
        *cursor += 1;
    }
}

fn find_tag_close(bytes: &[u8], mut cursor: usize) -> Option<usize> {
    while let Some(byte) = bytes.get(cursor) {
        if *byte == b'>' {
            return Some(cursor);
        }
        cursor += 1;
    }
    None
}

fn looks_like_html_tag(bytes: &[u8], start: usize) -> bool {
    let mut cursor = start.checked_add(1).unwrap_or(bytes.len());
    if bytes.get(cursor) == Some(&b'/') {
        cursor += 1;
    }
    bytes.get(cursor).is_some_and(u8::is_ascii_alphabetic)
}

fn find_markup_tag_end(bytes: &[u8], mut cursor: usize) -> Option<usize> {
    let mut quote = None;
    while let Some(byte) = bytes.get(cursor) {
        match (quote, *byte) {
            (Some(delimiter), byte) if delimiter == byte => quote = None,
            (None, b'\"' | b'\'') => quote = Some(*byte),
            (None, b'>') => return Some(cursor),
            _ => {}
        }
        cursor += 1;
    }
    None
}

fn find_bytes(bytes: &[u8], start: usize, needle: &[u8]) -> Option<usize> {
    bytes
        .get(start..)?
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|offset| start + offset)
}

fn is_raw_text_element(name: &str) -> bool {
    [
        "script", "style", "textarea", "title", "xmp", "iframe", "noembed", "noframes",
    ]
    .iter()
    .any(|element| name.eq_ignore_ascii_case(element))
}

fn find_raw_text_end(bytes: &[u8], mut cursor: usize, name: &str) -> Option<usize> {
    while let Some(start) = find_bytes(bytes, cursor, b"</") {
        let name_start = start + 2;
        let name_end = name_start + name.len();
        if bytes
            .get(name_start..name_end)
            .is_some_and(|candidate| candidate.eq_ignore_ascii_case(name.as_bytes()))
            && bytes
                .get(name_end)
                .is_some_and(|byte| byte.is_ascii_whitespace() || matches!(*byte, b'>' | b'/'))
        {
            return Some(start);
        }
        cursor = start + 2;
    }
    None
}

/// Every `python:`/`cli:` anchor appears as an `id="…"` on the page it names.
fn check_anchors(map: &ApiMap, site: &Path) -> Vec<Error> {
    let mut identifiers: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut failures = Vec::new();
    for (section, symbols) in [("python", &map.python), ("cli", &map.cli)] {
        for (symbol, target) in symbols {
            let Some((page, anchor)) = target.split_once('#') else {
                failures.push(unclassifiable(format!(
                    "`{symbol}` maps to `{target}` in the `{section}` section, which carries no \
                     `#anchor`; a page target without one is a link mkdocs cannot validate"
                )));
                continue;
            };
            if !identifiers.contains_key(page) {
                match read_identifiers(site, page) {
                    Ok(found) => {
                        identifiers.insert(page.to_owned(), found);
                    }
                    Err(error) => {
                        failures.push(error);
                        continue;
                    }
                }
            }
            let found = identifiers
                .get(page)
                .is_some_and(|ids| ids.contains(anchor));
            if !found {
                failures.push(unclassifiable(format!(
                    "`{symbol}` maps to `{target}`, and the built `{page}` carries no \
                     `id=\"{anchor}\"`. `mkdocs build --strict` validates only the anchors a page \
                     actually names, so this one would stay dead until some page happened to name \
                     it"
                )));
            }
        }
    }
    failures
}

/// The `id="…"` attributes of one built page.
///
/// The page's source path is `<name>.md`; mkdocs' directory-URL build writes it as
/// `<name>/index.html`, which is the mapping this reverses.
fn read_identifiers(site: &Path, page: &str) -> Result<BTreeSet<String>> {
    let built = site.join(page.trim_end_matches(".md")).join("index.html");
    let text = fs::read_to_string(&built).map_err(|io| {
        Error::io(
            Path::new(&format!(
                "{} (built from docs/{page}; run `{SITE_COMMAND}`)",
                built.display()
            )),
            io,
        )
    })?;
    Ok(html_identifiers(&text))
}

/// Wraps a message as this command's fail-closed error.
fn unclassifiable(detail: String) -> Error {
    Error::unclassifiable(CHECKER, detail)
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::FsPageTree;
    use super::{ITEM_PREFIXES, PageTree};
    use crate::generators::api_links;
    use crate::generators::api_links::ApiMap;
    use std::collections::{BTreeMap, BTreeSet};
    use std::fmt::Write as _;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Output};

    const CHILD_MODE: &str = "ATUNE_DEV_CHECK_API_LINKS_CHILD_MODE";
    const PROBE_PREFIX: &str = "ATUNE_DEV_CHECK_API_LINKS_PROBE:";

    use crate::test_support::TempDir;
    use std::{env, fs, iter, vec};

    fn write_file(path: &Path, contents: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, contents).unwrap();
    }

    #[derive(Clone, Copy)]
    enum WalkFailure {
        ReadDirectory,
        Entry,
        Metadata,
        IndexMetadata,
    }

    struct FailingPageTree {
        root: PathBuf,
        failure: WalkFailure,
    }

    impl PageTree for FailingPageTree {
        type Entries = vec::IntoIter<io::Result<PathBuf>>;

        fn read_dir(&self, path: &Path) -> io::Result<Self::Entries> {
            let entries = if matches!(self.failure, WalkFailure::ReadDirectory) {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "injected read_dir error",
                ))
            } else if matches!(self.failure, WalkFailure::Entry) {
                Ok(vec![Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "injected entry error",
                ))])
            } else if matches!(self.failure, WalkFailure::Metadata) {
                Ok(vec![Ok(path.join("struct.Inaccessible.html"))])
            } else if matches!(self.failure, WalkFailure::IndexMetadata) {
                Ok(vec![Ok(path.join("module"))])
            } else {
                Ok(Vec::new())
            }?;
            Ok(entries.into_iter())
        }

        fn is_dir(&self, path: &Path) -> io::Result<bool> {
            if matches!(self.failure, WalkFailure::Metadata)
                && path == self.root.join("struct.Inaccessible.html")
            {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "injected metadata error",
                ))
            } else if matches!(self.failure, WalkFailure::IndexMetadata)
                && path == self.root.join("module")
            {
                Ok(true)
            } else {
                Ok(false)
            }
        }

        fn has_index(&self, path: &Path) -> io::Result<bool> {
            if matches!(self.failure, WalkFailure::IndexMetadata)
                && path == self.root.join("module")
            {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "injected index metadata error",
                ))
            } else {
                Ok(true)
            }
        }
    }

    fn write_complete_fixture(map: &ApiMap, doc: &Path, site: &Path) {
        for path in map.rust.values() {
            write_file(&doc.join(path), b"synthetic rustdoc page");
        }
        write_file(&doc.join("atune/all.html"), b"rustdoc machinery");
        write_file(&doc.join("atune/sidebar-items.js"), b"rustdoc machinery");
        write_file(
            &doc.join("atune/static.files/theme.css"),
            b"rustdoc machinery",
        );
        write_file(
            &doc.join("atune/private/struct.Hidden.html"),
            b"private declaration page",
        );

        let mut identifiers: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for target in map.python.values().chain(map.cli.values()) {
            let Some((page, anchor)) = target.split_once('#') else {
                continue;
            };
            identifiers
                .entry(page.to_owned())
                .or_default()
                .insert(anchor.to_owned());
        }
        for (page, anchors) in identifiers {
            let built = site.join(page.trim_end_matches(".md")).join("index.html");
            let mut html = String::new();
            for anchor in anchors {
                writeln!(html, "<div id=\"{anchor}\"></div>").unwrap();
            }
            write_file(&built, html.as_bytes());
        }
    }

    #[test]
    fn cargo_metadata_json_decodes_escaped_target_path() {
        // The parser must preserve JSON-escaped path components exactly.
        let expected = PathBuf::from(r#"C:\workspace\atune "quoted" with spaces/Δ"#);
        let encoded = serde_json::to_string(expected.to_str().unwrap()).unwrap();
        let json = format!(r#"{{"packages":[],"target_directory":{encoded},"version":1}}"#);
        let metadata = super::parse_cargo_metadata(json.as_bytes()).unwrap();
        assert_eq!(metadata.target_directory, expected);
    }

    #[test]
    fn cargo_metadata_json_rejects_malformed_or_missing_target_fields() {
        for (json, expected) in [
            ("[]", "not an object"),
            ("{}", "returned no"),
            (r#"{"target_directory":null}"#, "not a string"),
            (r#"{"target_directory":7}"#, "not a string"),
            (r#"{"target_directory":""}"#, "is empty"),
            (r#"{"target_directory":"unterminated}"#, "invalid JSON"),
        ] {
            let error = super::parse_cargo_metadata(json.as_bytes()).expect_err(json);
            let message = error.to_string();
            assert!(message.contains(expected), "{json}: {message}");
        }
    }

    #[test]
    fn a_synthetic_page_walk_finds_items_and_modules_and_skips_machinery() {
        let fixture = TempDir::new("walk");
        let doc = fixture.path().join("doc");
        write_file(&doc.join("atune/index.html"), b"module");
        write_file(&doc.join("atune/struct.Study.html"), b"item");
        write_file(&doc.join("atune/module/index.html"), b"module");
        write_file(&doc.join("atune/module/enum.Kind.html"), b"item");
        write_file(&doc.join("atune/module/all.html"), b"machinery");
        write_file(&doc.join("atune/module/sidebar-items.js"), b"machinery");
        write_file(&doc.join("atune/module/struct.NotAnItem.txt"), b"malformed");
        write_file(
            &doc.join("atune/private/struct.Hidden.html"),
            b"private declaration page",
        );

        let mut pages = Vec::new();
        super::collect_pages(&doc.join("atune"), &doc, &mut pages).unwrap();
        pages.sort_unstable();
        assert_eq!(
            pages,
            [
                "atune/index.html",
                "atune/module/enum.Kind.html",
                "atune/module/index.html",
                "atune/struct.Study.html",
            ]
        );
        for page in &pages {
            let name = Path::new(page).file_name().unwrap().to_str().unwrap();
            assert!(
                name == "index.html" || ITEM_PREFIXES.iter().any(|kind| name.starts_with(kind)),
                "{page}"
            );
        }
    }

    #[test]
    fn synthetic_anchor_gate_reports_missing_page_anchor_and_malformed_html() {
        let fixture = TempDir::new("anchors");
        let site = fixture.path().join("site");
        write_file(
            &site.join("api/python/index.html"),
            br#"<h1 id="good">valid</h1>"#,
        );
        // A missing closing quote is malformed HTML and must not be mistaken
        // for the double-quoted attribute it searches for.
        write_file(
            &site.join("api/malformed/index.html"),
            br#"<h1 id="bad>malformed</h1>"#,
        );
        write_file(
            &site.join("reference/cli/index.html"),
            br#"<h1 id="atune-run">valid</h1>"#,
        );

        let mut python = BTreeMap::new();
        python.insert("python.good".to_owned(), "api/python.md#good".to_owned());
        python.insert(
            "python.missing".to_owned(),
            "api/python.md#missing".to_owned(),
        );
        python.insert(
            "python.malformed".to_owned(),
            "api/malformed.md#bad".to_owned(),
        );
        python.insert("python.absent".to_owned(), "api/absent.md#bad".to_owned());
        python.insert("python.no_anchor".to_owned(), "api/python.md".to_owned());
        let mut cli = BTreeMap::new();
        cli.insert(
            "atune run".to_owned(),
            "reference/cli.md#atune-run".to_owned(),
        );
        let map = ApiMap {
            crates: BTreeMap::new(),
            rust: BTreeMap::new(),
            python,
            cli,
        };

        let failures = super::check_anchors(&map, &site);
        assert_eq!(failures.len(), 4, "{failures:?}");
        let report = failures
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(report.contains("python.missing"), "{report}");
        assert!(report.contains("python.malformed"), "{report}");
        assert!(report.contains("api/absent.md"), "{report}");
        assert!(report.contains("python.no_anchor"), "{report}");
    }

    #[test]
    fn anchor_reader_accepts_only_actual_id_attributes() {
        let fixture = TempDir::new("html-ids");
        let site = fixture.path().join("site");
        write_file(
            &site.join("api/page/index.html"),
            br#"<div data-id="false" title='id="embedded"'></div>
<!-- <div id="comment"> -->
<script>const example = '<div id="script">';</script>
<style><div id="style"></style>
<textarea><div id="textarea"></textarea><title><div id="title"></title>
<xmp><div id="xmp"></xmp><iframe><div id="iframe"></iframe>
<noembed><div id="noembed"></noembed><noframes><div id="noframes"></noframes>
<div id="double"></div><div id='single'></div><div id=unquoted></div>
<div id=phantom/><div id id=duplicate></div>
<plaintext><div id="plaintext">"#,
        );

        let ids = super::read_identifiers(&site, "api/page.md").unwrap();
        assert_eq!(
            ids,
            BTreeSet::from(["double", "single", "unquoted", "phantom/"].map(str::to_owned))
        );
        assert!(!ids.contains("phantom"));

        write_file(
            &site.join("api/malformed/index.html"),
            b"<div title='unterminated <span id=phantom></span>",
        );
        let ids = super::read_identifiers(&site, "api/malformed.md").unwrap();
        assert!(ids.is_empty(), "{ids:?}");
    }

    #[test]
    fn anchor_gate_keeps_the_following_anchor_after_a_comment() {
        let fixture = TempDir::new("comment-anchor");
        let site = fixture.path().join("site");
        write_file(
            &site.join("api/page/index.html"),
            b"<!-- <!--><div id=visible></div>",
        );
        let map = ApiMap {
            crates: BTreeMap::new(),
            rust: BTreeMap::new(),
            python: BTreeMap::from([
                (
                    "python.missing".to_owned(),
                    "api/page.md#missing".to_owned(),
                ),
                (
                    "python.visible".to_owned(),
                    "api/page.md#visible".to_owned(),
                ),
            ]),
            cli: BTreeMap::new(),
        };

        let failures = super::check_anchors(&map, &site);
        let [failure] = failures.as_slice() else {
            panic!("expected only the missing anchor to fail, got: {failures:?}");
        };
        let diagnostic = failure.to_string();
        assert!(diagnostic.contains("python.missing"), "{diagnostic}");
        assert!(diagnostic.contains("#missing"), "{diagnostic}");
    }

    #[test]
    fn malformed_tag_recovery_skips_quoted_markup_and_advances_past_non_tags() {
        let text = "prefix '<div title=\"unterminated '><span id=hidden></span>";
        let ids = super::html_identifiers(text);
        assert!(ids.is_empty(), "malformed tag leaked ids: {ids:?}");

        let ids = super::html_identifiers("<!doctype html><div id=visible></div>");
        assert_eq!(ids, BTreeSet::from(["visible".to_owned()]));
    }

    #[test]
    fn html_tag_offsets_advance_past_the_closing_delimiter() {
        let tag = b"<div>";
        let end = tag.len() - 1;

        assert_eq!(super::recover_html_tag(tag, 0), tag.len());
        assert_eq!(super::advance_html_tag(tag, end, "div", false), tag.len());
    }

    #[test]
    fn anchor_gate_does_not_parse_markup_inside_a_tag_attribute() {
        let fixture = TempDir::new("attribute-anchor");
        let site = fixture.path().join("site");
        write_file(
            &site.join("api/page/index.html"),
            b"<div id=visible title='<b id=phantom>'></div>",
        );
        let map = ApiMap {
            crates: BTreeMap::new(),
            rust: BTreeMap::new(),
            python: BTreeMap::from([
                (
                    "python.visible".to_owned(),
                    "api/page.md#visible".to_owned(),
                ),
                (
                    "python.phantom".to_owned(),
                    "api/page.md#phantom".to_owned(),
                ),
            ]),
            cli: BTreeMap::new(),
        };

        let failures = super::check_anchors(&map, &site);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].to_string().contains("python.phantom"));
    }

    #[test]
    fn malformed_attribute_separator_does_not_hide_a_later_id() {
        let ids = super::html_identifiers("<div = id=visible></div>");
        assert_eq!(ids, BTreeSet::from(["visible".to_owned()]));
    }

    #[test]
    fn reverse_page_walk_fails_closed_on_read_entry_and_metadata_errors() {
        let fixture = TempDir::new("walk-errors");
        let doc = fixture.path().join("doc");
        let root = doc.join("atune");
        let map = ApiMap {
            crates: BTreeMap::new(),
            rust: BTreeMap::new(),
            python: BTreeMap::new(),
            cli: BTreeMap::new(),
        };

        for failure in [
            WalkFailure::ReadDirectory,
            WalkFailure::Entry,
            WalkFailure::Metadata,
            WalkFailure::IndexMetadata,
        ] {
            let tree = FailingPageTree {
                root: root.clone(),
                failure,
            };
            let failures = super::check_rust_reverse_with(&map, &doc, &tree);
            let [failure] = failures.as_slice() else {
                panic!("expected one failure, got: {failures:?}");
            };
            assert!(failure.to_string().contains("injected"), "{}", failure);
        }
    }

    #[cfg(unix)]
    #[test]
    fn reverse_page_walk_fails_closed_on_directory_symlink_cycle() {
        use std::os::unix;

        let fixture = TempDir::new("walk-symlink-cycle");
        let doc = fixture.path().join("doc");
        let root = doc.join("atune");
        write_file(&root.join("index.html"), b"module");
        unix::fs::symlink(&root, root.join("loop")).unwrap();
        let map = ApiMap {
            crates: BTreeMap::new(),
            rust: BTreeMap::new(),
            python: BTreeMap::new(),
            cli: BTreeMap::new(),
        };

        let failures = super::check_rust_reverse_with(&map, &doc, &FsPageTree);
        let [failure] = failures.as_slice() else {
            panic!("expected one failure, got: {failures:?}");
        };
        assert!(
            failure.to_string().contains("rustdoc tree at"),
            "{}",
            failure
        );
    }

    #[cfg(unix)]
    #[test]
    fn reverse_page_walk_fails_closed_on_dangling_module_index_symlink() {
        use std::os::unix;

        let fixture = TempDir::new("walk-dangling-index");
        let doc = fixture.path().join("doc");
        let root = doc.join("atune");
        let module = root.join("module");
        write_file(&root.join("index.html"), b"module");
        write_file(&module.join("struct.Ghost.html"), b"unclaimed ghost page");
        unix::fs::symlink(
            module.join("missing-index-target"),
            module.join("index.html"),
        )
        .unwrap();
        let map = ApiMap {
            crates: BTreeMap::new(),
            rust: BTreeMap::new(),
            python: BTreeMap::new(),
            cli: BTreeMap::new(),
        };

        let failures = super::check_rust_reverse_with(&map, &doc, &FsPageTree);
        let [failure] = failures.as_slice() else {
            panic!("expected one failure, got: {failures:?}");
        };
        assert!(failure.to_string().contains("index.html"), "{}", failure);
    }

    #[cfg(unix)]
    #[test]
    fn reverse_page_walk_fails_closed_on_nonfile_module_index_nodes() {
        use std::os::unix;

        for use_symlink in [false, true] {
            let fixture = TempDir::new("walk-nonfile-index");
            let doc = fixture.path().join("doc");
            let root = doc.join("atune");
            let module = root.join("module");
            write_file(&root.join("index.html"), b"module");
            write_file(&module.join("struct.Ghost.html"), b"unclaimed ghost page");
            let index = module.join("index.html");
            if use_symlink {
                let target = module.join("index-target");
                fs::create_dir(&target).unwrap();
                unix::fs::symlink(target, &index).unwrap();
            } else {
                fs::create_dir(&index).unwrap();
            }
            let map = ApiMap {
                crates: BTreeMap::new(),
                rust: BTreeMap::new(),
                python: BTreeMap::new(),
                cli: BTreeMap::new(),
            };

            let failures = super::check_rust_reverse_with(&map, &doc, &FsPageTree);
            let [failure] = failures.as_slice() else {
                panic!("symlink={use_symlink}: expected one failure, got: {failures:?}");
            };
            assert!(failure.to_string().contains("index.html"), "{}", failure);
        }
    }

    #[test]
    fn complete_synthetic_artifacts_pass_the_integration_gate() {
        let fixture = TempDir::new("complete");
        let doc = fixture.path().join("doc");
        let site = fixture.path().join("site");
        let map = api_links::map().unwrap();
        write_complete_fixture(&map, &doc, &site);

        super::check(Some(doc), Some(site)).expect("complete API link fixtures pass");
    }

    #[test]
    fn absent_and_partial_artifacts_fail_closed_at_the_integration_boundary() {
        let fixture = TempDir::new("missing");
        let absent_doc = fixture.path().join("absent-doc");
        let absent_site = fixture.path().join("absent-site");
        let failures = super::check(Some(absent_doc.clone()), Some(absent_site.clone()))
            .expect_err("absent rendered artifacts must be an integration failure");
        let report = failures
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            report.contains(&absent_doc.display().to_string()),
            "{report}"
        );
        assert!(
            report.contains(&absent_site.display().to_string()),
            "{report}"
        );
        assert!(report.contains("missing input is an error"), "{report}");

        let partial_doc = fixture.path().join("partial-doc");
        let partial_site = fixture.path().join("partial-site");
        fs::create_dir_all(partial_doc.join("atune")).unwrap();
        fs::create_dir_all(&partial_site).unwrap();
        let failures = super::check(Some(partial_doc), Some(partial_site))
            .expect_err("partial rendered artifacts must be an integration failure");
        let report = failures
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(report.contains("atune/index.html"), "{report}");
        assert!(report.contains("built from docs/"), "{report}");
    }

    #[test]
    fn metadata_environment_cases_run_in_child() {
        if let Ok(mode) = env::var(CHILD_MODE) {
            match mode.as_str() {
                "target" => {
                    let tree = super::rustdoc_tree().unwrap();
                    println!("{PROBE_PREFIX}target={}", tree.display());
                }
                "failure" => {
                    let error = super::rustdoc_tree().expect_err("fake Cargo must fail");
                    println!("{PROBE_PREFIX}failure={error}");
                }
                other => panic!("unknown metadata child mode: {other}"),
            }
            return;
        }

        let fixture = TempDir::new("metadata-child");
        // Windows forbids quotes in file names, so only Unix covers them.
        let targets: Vec<PathBuf> = iter::once(fixture.path().join("target with spaces-Δ"))
            .chain(cfg!(unix).then(|| fixture.path().join(r#"target "quoted" \backslash-Δ"#)))
            .collect();
        for target in &targets {
            let output = run_child("target", target, None);
            assert!(
                output.status.success(),
                "metadata child failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let observed = probe_line(&output, "target=");
            assert_eq!(PathBuf::from(observed), target.join("doc"));
        }

        #[cfg(unix)]
        {
            let cargo = write_failing_cargo(fixture.path());
            let output = run_child(
                "failure",
                &fixture.path().join("target failure"),
                Some(&cargo),
            );
            assert!(
                output.status.success(),
                "failure child did not complete:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let report = String::from_utf8_lossy(&output.stdout);
            assert!(
                report.contains("synthetic cargo metadata failure"),
                "{report}"
            );
            assert!(report.contains("failed with"), "{report}");
        }
    }

    fn run_child(mode: &str, target: &Path, cargo_path: Option<&Path>) -> Output {
        let mut command = Command::new(env::current_exe().unwrap());
        command
            .args([
                "check_api_links::tests::metadata_environment_cases_run_in_child",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD_MODE, mode)
            .env("CARGO_TARGET_DIR", target)
            .env("CARGO_NET_OFFLINE", "true");
        if let Some(cargo_path) = cargo_path {
            command.env("CARGO", cargo_path);
        }
        command.output().unwrap()
    }

    fn probe_line(output: &Output, suffix: &str) -> String {
        let marker = format!("{PROBE_PREFIX}{suffix}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut matches = stdout.lines().filter_map(|line| {
            let offset = line.find(&marker)?;
            let is_token = offset == 0
                || line[..offset]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace);
            is_token.then(|| line[offset + marker.len()..].to_owned())
        });
        let observed = matches.next();
        assert!(
            matches.next().is_none(),
            "child printed {marker} more than once:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        observed.unwrap_or_else(|| {
            panic!(
                "child did not print {marker}:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            )
        })
    }

    #[cfg(unix)]
    fn write_failing_cargo(root: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let path = root.join("fake-cargo");
        write_file(
            &path,
            b"#!/bin/sh\nprintf '%s\\n' 'synthetic cargo metadata failure' >&2\nexit 23\n",
        );
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&path, permissions).unwrap();
        path
    }
}
