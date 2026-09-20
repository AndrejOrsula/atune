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
use std::process::Output;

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

/// The one Cargo metadata field needed to find rustdoc output.
#[derive(Debug, PartialEq, Eq)]
struct CargoMetadata {
    target_directory: PathBuf,
}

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
    clippy::too_many_lines,
    reason = "tests may panic"
)]
mod tests {
    use super::{
        ITEM_PREFIXES, UNCLAIMABLE, check, check_anchors, collect_pages, parse_cargo_metadata,
        rustdoc_tree,
    };
    use crate::generators::api_links;
    use std::collections::{BTreeMap, BTreeSet};
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Output};
    use std::sync::atomic::{AtomicU64, Ordering};

    const CHILD_MODE: &str = "ATUNE_DEV_CHECK_API_LINKS_CHILD_MODE";
    const PROBE_PREFIX: &str = "ATUNE_DEV_CHECK_API_LINKS_PROBE:";

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            for _ in 0..1_000 {
                let path = std::env::temp_dir().join(format!(
                    "atune-dev-check-api-links-{label}-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Self { path },
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(error) => panic!("failed to create {}: {error}", path.display()),
                }
            }
            panic!("could not allocate a unique temporary directory")
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn write_file(path: &Path, contents: &[u8]) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, contents).unwrap();
    }

    fn write_complete_fixture(map: &api_links::ApiMap, doc: &Path, site: &Path) {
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
        let metadata = parse_cargo_metadata(json.as_bytes()).unwrap();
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
            let error = parse_cargo_metadata(json.as_bytes()).expect_err(json);
            let message = error.to_string();
            assert!(message.contains(expected), "{json}: {message}");
        }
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
        collect_pages(&doc.join("atune"), &doc, &mut pages);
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
        let map = api_links::ApiMap {
            crates: BTreeMap::new(),
            rust: BTreeMap::new(),
            python,
            cli,
        };

        let failures = check_anchors(&map, &site);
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
    fn complete_synthetic_artifacts_pass_the_integration_gate() {
        let fixture = TempDir::new("complete");
        let doc = fixture.path().join("doc");
        let site = fixture.path().join("site");
        let map = api_links::map().unwrap();
        write_complete_fixture(&map, &doc, &site);

        assert!(check(Some(doc), Some(site)).is_ok());
    }

    #[test]
    fn absent_and_partial_artifacts_fail_closed_at_the_integration_boundary() {
        let fixture = TempDir::new("missing");
        let absent_doc = fixture.path().join("absent-doc");
        let absent_site = fixture.path().join("absent-site");
        let failures = check(Some(absent_doc.clone()), Some(absent_site.clone()))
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
        std::fs::create_dir_all(partial_doc.join("atune")).unwrap();
        std::fs::create_dir_all(&partial_site).unwrap();
        let failures = check(Some(partial_doc), Some(partial_site))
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
        if let Ok(mode) = std::env::var(CHILD_MODE) {
            match mode.as_str() {
                "target" => {
                    let tree = rustdoc_tree().unwrap();
                    println!("{PROBE_PREFIX}target={}", tree.display());
                }
                "failure" => {
                    let error = rustdoc_tree().expect_err("fake Cargo must fail");
                    println!("{PROBE_PREFIX}failure={error}");
                }
                other => panic!("unknown metadata child mode: {other}"),
            }
            return;
        }

        let fixture = TempDir::new("metadata-child");
        let mut targets = vec![fixture.path().join("target with spaces-Δ")];
        #[cfg(unix)]
        targets.push(fixture.path().join(r#"target "quoted" \backslash-Δ"#));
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
        let mut command = Command::new(std::env::current_exe().unwrap());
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
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .find_map(|line| line.strip_prefix(&marker).map(str::to_owned))
            .unwrap_or_else(|| {
                panic!(
                    "child did not print {marker}:\n{}\n{}",
                    String::from_utf8_lossy(&output.stdout),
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
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&path, permissions).unwrap();
        path
    }
}
