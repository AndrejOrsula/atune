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
//!    claimed by some `rust:` value, except the entries of [`UNCLAIMABLE`], each of
//!    which carries the reason it cannot be claimed. This is the direction that
//!    finds a symbol the guide can never link to.
//! 3. **Anchors, Python and CLI.** Every `python:`/`cli:` target's anchor appears
//!    as an `id="…"` on the page it names. `mkdocs build --strict` validates only
//!    the anchors a page actually *names*, so two dead ones sat in the map until
//! this check found them.
//!
//! # Fail-closed on a missing input
//!
//! A missing rustdoc tree or a missing `site/` is an **error**, never a skipped
//! check: a green `check-api-links` that ran none of its checks would be a
//! check that passed because it had nothing to look at.
//!
//! # What this command does *not* check
//!
//! It never reads `docs/api_links.yml`. It calls [`api_links::map`] and checks the
//! values the generator *would* write — so a hand-edited map is invisible here, and
//! a bite test that corrupts the file produces no failure at all (measured). That
//! is deliberate, and it is sound only as a **pair**: `generate-all --mode check`
//! is what proves the file equals `map()`'s output, and this command is what proves
//! `map()`'s output resolves. Run one without the other and a hand-edited map slips
//! through — which is why puts both in the same job.
//!
//! The alternative, parsing the YAML back, was rejected: it adds a parser to a tool
//! that has deliberately avoided one, and it lets the checker and the generator
//! drift apart in their reading of the same bytes, which is the failure the map
//! exists to prevent one level up.

use crate::error::{Error, Result};
use crate::generated_doc::repo_root;
use crate::generators::api_links;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// This command's name, for fail-closed error messages.
const CHECKER: &str = "check-api-links";

/// The crate whose rustdoc subtree the reverse check covers.
///
/// The facade, and only the facade. The map's Rust half is the facade's own
/// re-export lists, so it is the one crate whose coverage is answerable: demanding
/// that every page of `atune_core`'s tree be claimed would demand a map of a crate
/// the guide deliberately does not document symbol by symbol (: each API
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

/// Pages in the facade's tree that no map key can claim, and why.
///
/// Written as a list of `(prefix, reason)` rather than left to a comment, because
/// the reverse check is only worth having if every exception to it is stated. A
/// page matching a prefix here is skipped and the reason is printed in the
/// summary, so the exceptions stay visible rather than becoming invisible once
/// they are written down.
const UNCLAIMABLE: [(&str, &str); 1] = [(
    "atune/prelude/",
    "the prelude re-exports names that are `atune::*` by construction — the `catalog` generator \
     fails if the two lists ever disagree — and rustdoc inlines each one into a page of its own \
     here; a page naming `atune::prelude::Study` is naming `atune::Study`, which the map does carry",
)];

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
) -> core::result::Result<(), Vec<Error>> {
    let map = api_links::map().map_err(|error| vec![error])?;
    let doc = match doc_dir.map_or_else(rustdoc_tree, Ok) {
        Ok(doc) => doc,
        Err(error) => return Err(vec![error]),
    };
    let site = site_dir.unwrap_or_else(|| repo_root().join(SITE_DIR));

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
        for (prefix, reason) in UNCLAIMABLE {
            println!("  not claimed by design: {prefix} — {reason}");
        }
        return Ok(());
    }
    Err(failures)
}

/// The rustdoc output directory, read from cargo rather than assumed.
///
/// `target/doc` is wrong on this workspace: `CARGO_TARGET_DIR` points elsewhere,
/// which is the same trap found in the copy step, where
/// `cp -r $CARGO_TARGET_DIR/doc` read `cp -r /doc` because the variable was never
/// exported.
fn rustdoc_tree() -> Result<PathBuf> {
    let output = std::process::Command::new(cargo())
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(repo_root())
        .output()
        .map_err(|io| Error::io("cargo metadata", io))?;
    if !output.status.success() {
        return Err(unclassifiable(format!(
            "`cargo metadata` failed with {}, so the rustdoc tree's location is unknown; pass \
             --doc-dir to say where it is",
            output.status
        )));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    // One field out of a large document, and pulling in a JSON parser for it would
    // add a dependency to a `publish = false` tool to read one string. The key is
    // emitted by cargo, so its spelling is fixed.
    let target = text
        .split("\"target_directory\":\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .ok_or_else(|| {
            unclassifiable(
                "`cargo metadata` printed no `target_directory`, so the rustdoc tree's location is \
                 unknown; pass --doc-dir to say where it is"
                    .to_owned(),
            )
        })?;
    Ok(PathBuf::from(target).join("doc"))
}

/// The cargo that invoked this tool, so a non-default toolchain stays consistent.
fn cargo() -> String {
    std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned())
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
fn check_rust_forward(map: &api_links::ApiMap, doc: &Path) -> Vec<Error> {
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
fn check_rust_reverse(map: &api_links::ApiMap, doc: &Path) -> Vec<Error> {
    let claimed: BTreeSet<&str> = map.rust.values().map(String::as_str).collect();
    let mut unclaimed: Vec<String> = Vec::new();
    collect_pages(&doc.join(FACADE_TREE), doc, &mut unclaimed);
    unclaimed.sort();
    unclaimed
        .into_iter()
        .filter(|page| !claimed.contains(page.as_str()))
        .filter(|page| {
            !UNCLAIMABLE
                .iter()
                .any(|(prefix, _)| page.starts_with(prefix))
        })
        .map(|page| {
            unclassifiable(format!(
                "the rustdoc tree has `{page}` and no map key resolves to it, so no page on this \
                 site can link to that symbol. Teach the generator to walk it, or add it to \
                 `UNCLAIMABLE` with the reason it cannot be named"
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
/// under `atune/open_storage/`, `atune/carbs/acquisition/`, `atune/gp/logei/`,
/// `atune/gp/erfcx/` and `atune/gp/mle/`, are that artefact. Demanding a key for
/// them would demand a key for a path nobody can write.
fn collect_pages(directory: &Path, doc: &Path, into: &mut Vec<String>) {
    if directory != doc.join(FACADE_TREE) && !directory.join("index.html").is_file() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_pages(&path, doc, into);
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let is_html = path
            .extension()
            .is_some_and(|extension| extension == "html");
        let is_page = is_html
            && (name == "index.html" || ITEM_PREFIXES.iter().any(|kind| name.starts_with(kind)));
        if !is_page {
            continue;
        }
        if let Ok(relative) = path.strip_prefix(doc) {
            into.push(relative.to_string_lossy().replace('\\', "/"));
        }
    }
}

/// Every `python:`/`cli:` anchor appears as an `id="…"` on the page it names.
fn check_anchors(map: &api_links::ApiMap, site: &Path) -> Vec<Error> {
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
                     it."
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
    let text = std::fs::read_to_string(&built).map_err(|io| {
        Error::io(
            format!(
                "{} (built from docs/{page}; run `{SITE_COMMAND}`)",
                built.display()
            ),
            io,
        )
    })?;
    let mut identifiers = BTreeSet::new();
    for candidate in text.split("id=\"").skip(1) {
        if let Some(value) = candidate.split('"').next() {
            identifiers.insert(value.to_owned());
        }
    }
    Ok(identifiers)
}

/// Wraps a message as this command's fail-closed error.
fn unclassifiable(detail: String) -> Error {
    Error::unclassifiable(CHECKER, detail)
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests may panic"
)]
mod tests {
    use super::{ITEM_PREFIXES, UNCLAIMABLE, collect_pages, rustdoc_tree};
    use std::path::Path;

    #[test]
    fn the_rustdoc_tree_is_read_from_cargo_not_assumed() {
        // `target/doc` is wrong on this workspace, which is the whole point.
        let tree = rustdoc_tree().unwrap();
        assert!(tree.ends_with("doc"), "{}", tree.display());
        assert!(tree.is_absolute(), "{}", tree.display());
    }

    #[test]
    fn every_unclaimable_entry_carries_a_reason() {
        for (prefix, reason) in UNCLAIMABLE {
            assert!(prefix.ends_with('/'), "{prefix} should name a directory");
            // A one-word reason is how an exception becomes invisible.
            assert!(reason.split_whitespace().count() > 8, "{prefix}: {reason}");
        }
    }

    #[test]
    fn a_page_walk_finds_items_and_modules_and_skips_machinery() {
        let doc = match rustdoc_tree() {
            Ok(doc) if doc.join("atune").is_dir() => doc,
            // The tree is a build artefact; this test is about the walk, and the
            // command itself refuses to run without it (`require_dir`).
            _ => return,
        };
        let mut pages = Vec::new();
        collect_pages(&doc.join("atune"), &doc, &mut pages);
        assert!(pages.iter().any(|page| page == "atune/index.html"));
        assert!(
            pages
                .iter()
                .any(|page| page == "atune/struct.Study.html" || page == "atune/trait.Sampler.html")
        );
        // Rustdoc's own machinery is not a symbol's page. `/all.html` exactly:
        // `fn.run_all.html` is a real page of the conformance suite and *ends*
        // with the same six characters, which a looser assertion mistakes for it.
        assert!(
            !pages.iter().any(|page| page.ends_with("/all.html")),
            "{pages:?}"
        );
        for page in &pages {
            let name = Path::new(page).file_name().unwrap().to_str().unwrap();
            assert!(
                name == "index.html" || ITEM_PREFIXES.iter().any(|kind| name.starts_with(kind)),
                "{page}"
            );
        }
    }
}
