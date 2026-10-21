//! `api-links` — `docs/api_links.yml`, the checked API-link map.
//!
//! # What the map is for
//!
//! Prose never spells a reference URL. A page names a *symbol* —
//! `atune::Study`, `atune.create_study`, `atune run` — and `code_header` in
//! `docs/_build/macros.py` resolves it through this file. Polars logs a warning
//! for a key it cannot find; atune generates the map from the current API
//! instead, so `cargo dev generate-all --mode check` fails on an identifier the
//! API no longer carries.
//!
//! # The one rule that decides a Rust link, encoded rather than answered
//!
//! a symbol from a **published** crate, on a **released** site version,
//! links to `docs.rs/<crate>/<version>/…`, which is where a Rust reader goes by
//! reflex; everything else — the `dev` version, and any symbol from a
//! `publish = false` crate — links to that version's `/api/rust/`, which is built
//! for *every* site version precisely so the unpublished crates have a reference
//! at all.
//!
//! Nothing is released yet, so today every Rust symbol resolves to the
//! self-hosted form. That is an *answer*, and the answer is not what this
//! generator writes. It writes the two URL templates and the two crate lists —
//! read from each manifest's own `publish` key — and the resolver applies them
//! against the version being built. Publishing `atune 0.1` therefore changes no
//! byte of this file and no line of any page: it changes which branch the
//! resolver takes.
//!
//! # Three registries, no wheel
//!
//! - **Rust**: the facade's own re-export lists in `crates/atune/src/lib.rs`, the
//!  same registry the `catalog` generator reads. A name is followed to its
//!   declaration to learn its *kind*, because rustdoc's file name is
//!   `struct.Foo.html` / `trait.Foo.html` / `fn.foo.html` / `foo/index.html`, and
//!   a kind this generator cannot determine is an error rather than a guess.
//! - **Python**: the live module, through the embedded interpreter
//!   [`atune_python::init_python`] the `pystub` generator already starts. **No
//!   wheel** — see the note below.
//! - **CLI**: `atune_cli::Cli::command()`, the same clap tree the `cli` generator
//!   walks, so a command appears in the map because clap knows about it.
//!
//! This generator was once recorded as needing a **built wheel**, which is why it
//! alone was to wait for `docs.yml`. Measured: it does not. The Python half of the
//! map is the module's `__all__` and its classes' members, which
//! `append_to_inittab!` + `Python::initialize()` deliver in-process exactly as they
//! do for `pystub`. That leaves the full **twelve-generator** registry checkable in
//! the fast per-push gate.
//!
//! # Where a Rust re-export's page actually lives
//!
//! Measured against `cargo doc --workspace --all-features --no-deps`, because
//! guessing a URL shape is how a link map starts lying:
//!
//! | Re-export | Page |
//! |---|---|
//! | `pub use atune_core::sampler::Random;` in `pub mod sampler` | `atune/sampler/struct.Random.html` |
//! | `pub use crate::gp::GpEi;` in `pub mod sampler` | `atune/gp/struct.GpEi.html`, **not** `atune/sampler/…` |
//! | `pub use open_storage::open_storage;` (private `mod`) | `atune/fn.open_storage.html` |
//! | `pub use auto_sampler::auto_sampler;` (`pub mod`) | `atune/auto_sampler/fn.auto_sampler.html` |
//!
//! The rule behind all four: rustdoc **inlines** a re-export whose original path
//! is not publicly reachable — every cross-crate one, and a same-crate one out of
//! a private module — and merely *links* one whose original is public, leaving the
//! page at the declaration site. So a same-crate re-export out of a `pub mod`
//! resolves to the source module, and everything else resolves to the
//! re-exporting module.
//!
//! "Publicly reachable" is transitive and is computed rather than assumed:
//! [`Sources::public_scopes`](rust::Sources::public_scopes) holds every module scope with a `pub` chain all the
//! way to its crate root. Testing only a path's *first* segment was enough while
//! the walk stopped at the crate root and wrong the moment it did not.
//!
//! Two further rules the walk depends on, both measured the same way:
//!
//! - **A macro is documented at its crate's root**, however deep the file it is
//!   written in. `#[macro_export] macro_rules! storage_conformance_tests` lives in
//!   `atune_core::storage::conformance` and its only path is
//!   `atune_core::storage_conformance_tests`. Same for every proc macro.
//! - **A crate's tree is named after its lib target, not its package.**
//!   `atune_py` is `[lib] name = "atune"`, so `cargo doc` writes it into the
//!   *facade's* directory and it has no tree of its own.
//!
//! # What the map carries, and what it deliberately does not
//!
//! It carries every module the facade exports **and that module's members**, at
//! whatever depth: `atune::storage::conformance::run_all`,
//! `atune::space::dsl::parse`, `atune::pb2::gp::TvGp`. It also carries one key per
//! crate whose rustdoc tree is its own, so a page can link a crate's reference as a
//! whole. `cargo dev check-api-links` checks both directions of that against
//! a built tree.
//!
//! **Rust members of an item.** `atune::Study` is in the map; `Study::optimize` is
//! not. rustdoc's member anchors differ by kind (`#method.x`, `#tymethod.x`,
//! `#associatedconstant.X`) and none of them is derivable from a re-export list, so
//! a member key would be a guessed anchor — and a generator never invents structure
//! the code does not have. Python members *are* carried, because `mkdocstrings` mints one anchor
//! per member and the site build validates it.
//!
//! **The prelude's members.** `atune::prelude::Study` is `atune::Study` by
//! construction — the `catalog` generator fails if the two lists ever disagree —
//! and `atune::prelude::Arc` is `std`'s. The module itself is in the map; its
//! names are reached under their crate-root keys.
//!
//! **Anything under a private module.** `atune::gp::kernel` does not resolve, so
//! `atune/gp/kernel/struct.Matern52.html` — which rustdoc writes anyway — is a page
//! no path names; the one a reader reaches is the inlined
//! `atune/gp/struct.Matern52.html`, which the map does carry.

mod cli;
mod python;
mod rust;

use super::pystub;
use crate::error::{Error, Result};
use crate::generated_doc::{Framing, GeneratedDoc, repo_root};
use cli::cli_symbols;
use python::python_symbols;
use rust::rust_symbols;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "api-links";

/// The facade, whose re-export lists are the Rust half of the map.
const FACADE: &str = "crates/atune/src";

/// The facade's crate root, which holds every re-export list.
const FACADE_LIB: &str = "crates/atune/src/lib.rs";

/// The model crate the facade re-exports from.
const CORE: &str = "crates/atune_core/src";

/// The derive crate, whose one proc macro the facade re-exports.
const DERIVE: &str = "crates/atune_derive/src";

/// The workspace's crate directory, one manifest per subdirectory.
const CRATES_DIR: &str = "crates";

/// The facade's name, and the first path segment of every symbol it exports.
const FACADE_CRATE: &str = "atune";

/// The module whose members are the crate root's own (see the module docs).
const PRELUDE: &str = "prelude";

/// The mkdocs page carrying the Python reference.
const PYTHON_PAGE: &str = "api/python.md";

/// The mkdocs page carrying the CLI reference.
const CLI_PAGE: &str = "reference/cli.md";

/// The clap-synthesised subcommand, which is not part of atune's surface.
const SYNTHETIC_SUBCOMMAND: &str = "help";

/// How many re-exports of a re-export this generator will follow.
///
/// `atune::study::Cursor` is two hops — the facade re-exports
/// `atune_core::study::Cursor`, which re-exports `crate::storage::Cursor`. The
/// bound exists so a cyclic `pub use` is an error rather than a hang.
const MAX_HOPS: usize = 8;

/// The three Python submodules that have no `mkdocstrings` anchors of their own,
/// and the section heading each one's symbols are pointed at instead.
///
/// `mkdocstrings` resolves `::: atune.samplers` by looking for a file, and a
/// `#[pymodule]` submodule of a compiled package has none — measured, not assumed.
/// `docs/api/python.md` therefore documents the three by hand under
/// ``## `atune.samplers` ``, ``## `atune.schedulers` ``, and ``## `atune.pb2` ``. These headings are
/// the honest target for a submodule symbol: the section that describes it. The
/// anchors are written here rather than read off the page, because a page is not a
/// registry; `mkdocs build --strict` validates them on every build through
/// `validation.links.anchors`, so a renamed heading is a red build rather than a
/// dead link.
const SUBMODULE_SECTIONS: [(&str, &str); 3] = [
    ("atune.samplers", "atunesamplers"),
    ("atune.schedulers", "atuneschedulers"),
    ("atune.pb2", "atunepb2"),
];

/// Generates the API-link map.
#[derive(Debug)]
pub struct ApiLinks;

impl GeneratedDoc for ApiLinks {
    fn path(&self) -> &'static str {
        "docs/api_links.yml"
    }

    fn label(&self) -> &'static str {
        "api-links"
    }

    fn framing(&self) -> Framing {
        // A `.yml` cannot carry an HTML comment, so there is nowhere to hide the
        // `<!-- Begin auto-generated … -->` pair — the same accommodation `pystub`
        // needed for a `.pyi`. The whole file is generated and the
        // `# @generated` banner on its first line is the pragma's replacement.
        Framing::WholeFile
    }

    fn render(&self) -> Result<String> {
        let map = map()?;
        render_yaml(&map.crates, &map.rust, &map.python, &map.cli)
    }
}

/// The map's contents, before they are rendered.
///
/// Exists so that `cargo dev check-api-links` can verify the *values* against a
/// built rustdoc tree and a built site without parsing the YAML back — which
/// would add a parser, and worse, would let the checker and the generator drift
/// apart in their reading of the same file. `generate-all --mode check` already
/// guarantees the file on disk is what [`map`] produces, so checking `map`'s
/// output is checking the file.
#[derive(Debug)]
pub struct ApiMap {
    /// Every workspace crate, and whether it is published.
    pub crates: BTreeMap<String, bool>,
    /// `atune::Study` → `atune/struct.Study.html`, a path in a rustdoc tree.
    pub rust: BTreeMap<String, String>,
    /// `atune.Study` → `api/python.md#atune.Study`, a page in this site.
    pub python: BTreeMap<String, String>,
    /// `atune run` → `reference/cli.md#atune-run`, a page in this site.
    pub cli: BTreeMap<String, String>,
}

/// Reads the three registries and the crate classification.
///
/// # Errors
///
/// Anything the three halves cannot classify: a manifest without a `publish`
/// key it can read, a facade export whose rustdoc page cannot be determined, a
/// live Python symbol the submodule invariant rejects, a command clap spells with
/// a character the `toc` slug would not round-trip.
pub fn map() -> Result<ApiMap> {
    let crates = workspace_crates()?;
    let rust = rust_symbols(&crates)?;
    let python = python_symbols()?;
    let cli = cli_symbols()?;
    check_crates_cover_rust(&crates, &rust)?;
    Ok(ApiMap {
        crates,
        rust,
        python,
        cli,
    })
}

// ---------------------------------------------------------------------------
// The crate lists: which category a symbol falls into
// ---------------------------------------------------------------------------

/// Every workspace crate, and whether it is published to crates.io.
///
/// Read from each manifest's own `publish` key, so the two lists in the map are
/// the tree's answer rather than a copy of a prose list — which was already wrong
/// when this generator was written: it named four `publish = false` crates, and
/// there were six.
fn workspace_crates() -> Result<BTreeMap<String, bool>> {
    let directory = repo_root().join(CRATES_DIR);
    let mut directories: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&directory).map_err(|io| Error::io(CRATES_DIR, io))? {
        let entry = entry.map_err(|io| Error::io(CRATES_DIR, io))?;
        if entry
            .file_type()
            .map_err(|io| Error::io(CRATES_DIR, io))?
            .is_dir()
        {
            directories.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    // `read_dir` yields in filesystem order, which is neither sorted nor stable
    // across machines, and `--mode check` is a byte comparison.
    directories.sort();

    let mut crates = BTreeMap::new();
    for child in directories {
        let manifest = format!("{CRATES_DIR}/{child}/Cargo.toml");
        let text = std::fs::read_to_string(repo_root().join(&manifest))
            .map_err(|io| Error::io(&manifest, io))?;
        let document: toml_edit::DocumentMut = text
            .parse()
            .map_err(|error| unclassifiable(format!("{manifest} is not valid TOML: {error}")))?;
        let package = document
            .get("package")
            .and_then(toml_edit::Item::as_table_like)
            .ok_or_else(|| unclassifiable(format!("{manifest} has no `[package]` table")))?;
        let name = package
            .get("name")
            .and_then(|item| item.as_str())
            .ok_or_else(|| unclassifiable(format!("{manifest} has no `package.name`")))?
            .to_owned();
        let published = match package.get("publish") {
            None => true,
            Some(item) => item.as_bool().ok_or_else(|| {
                unclassifiable(format!(
                    "{manifest}: `publish` is not a boolean, so this generator cannot tell whether \
                     `{name}` reaches docs.rs; teach it the registry-list form before shipping it"
                ))
            })?,
        };
        crates.insert(name, published);
    }
    Ok(crates)
}

/// Every crate whose rustdoc tree is its own, and therefore has a root page.
///
/// A crate's rustdoc directory is its **lib target's** name, not its package's, and
/// the two differ here: `atune_py` is `[lib] name = "atune"`, because the compiled
/// module has to be `atune.so` for `import atune` to work. So `cargo doc
/// --workspace` writes it into the *facade's* directory and there is no
/// `atune_py/` tree at all — measured: `target/doc/` has nine crate directories for
/// ten workspace crates, and `atune_py/index.html` does not exist.
///
/// Read from each manifest rather than special-cased by name, and expressed as the
/// rule that makes it decidable: a crate has a tree of its own exactly when its lib
/// target is named after itself. Nothing here needs to know which crate that
/// excludes.
fn crates_with_own_tree(crates: &BTreeMap<String, bool>) -> Result<BTreeSet<String>> {
    let mut owned = BTreeSet::new();
    for name in crates.keys() {
        // Manifest paths are the *directory* names, which need not equal the
        // package name; found by re-reading the same directory listing.
        let Some(manifest) = manifest_of(name)? else {
            continue;
        };
        let text = std::fs::read_to_string(repo_root().join(&manifest))
            .map_err(|io| Error::io(&manifest, io))?;
        let document: toml_edit::DocumentMut = text
            .parse()
            .map_err(|error| unclassifiable(format!("{manifest} is not valid TOML: {error}")))?;
        let lib_name = document
            .get("lib")
            .and_then(toml_edit::Item::as_table_like)
            .and_then(|lib| lib.get("name"))
            .and_then(|item| item.as_str())
            .map_or_else(|| name.replace('-', "_"), ToOwned::to_owned);
        if &lib_name == name {
            owned.insert(name.clone());
        }
    }
    Ok(owned)
}

/// The manifest that declares a package of this name.
fn manifest_of(package: &str) -> Result<Option<String>> {
    let directory = repo_root().join(CRATES_DIR);
    for entry in std::fs::read_dir(&directory).map_err(|io| Error::io(CRATES_DIR, io))? {
        let entry = entry.map_err(|io| Error::io(CRATES_DIR, io))?;
        let child = entry.file_name().to_string_lossy().into_owned();
        let manifest = format!("{CRATES_DIR}/{child}/Cargo.toml");
        let Ok(text) = std::fs::read_to_string(repo_root().join(&manifest)) else {
            continue;
        };
        let Ok(document) = text.parse::<toml_edit::DocumentMut>() else {
            continue;
        };
        let name = document
            .get("package")
            .and_then(toml_edit::Item::as_table_like)
            .and_then(|table| table.get("name"))
            .and_then(|item| item.as_str());
        if name == Some(package) {
            return Ok(Some(manifest));
        }
    }
    Ok(None)
}

/// Fails if a Rust symbol's page sits in a crate the map does not classify.
///
/// The resolver reads the crate out of the first segment of a rustdoc path and
/// looks it up in the two lists. A path naming a crate in neither would silently
/// take the `/api/rust/` branch and look right, so it is an error here instead.
fn check_crates_cover_rust(
    crates: &BTreeMap<String, bool>,
    rust: &BTreeMap<String, String>,
) -> Result<()> {
    for (symbol, path) in rust {
        let crate_name = path.split('/').next().unwrap_or_default();
        if !crates.contains_key(crate_name) {
            return Err(unclassifiable(format!(
                "`{symbol}` resolves to `{path}`, whose first segment `{crate_name}` is not a \
                 workspace crate; the resolver reads the crate from there to decide between \
                 docs.rs and /api/rust/ and cannot classify it"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/// `mkdocs.yml`'s `site_url`, with a guaranteed trailing slash.
///
/// The one place the published site's own address is written down. puts it in
/// the map so the resolver never reads it from a live config that `mike` has
/// already rewritten; the map still has exactly one source, which is
/// this file.
///
/// A line scan rather than a YAML parse. `mkdocs.yml` carries mkdocs-material's
/// `!relative` tag, which a strict YAML loader refuses outright, and `atune_dev`
/// has no YAML dependency to add for one scalar. Fail-closed: a missing or
/// commented-out `site_url` is an error naming the file, not a default.
///
/// A line scan still has to read the line the way YAML does, though — see
/// [`scalar`].
pub(crate) fn site_base() -> Result<String> {
    const CONFIG: &str = "mkdocs.yml";
    const KEY: &str = "site_url:";

    let path = repo_root().join(CONFIG);
    let text = std::fs::read_to_string(&path).map_err(|source| Error::io(&path, source))?;
    let value = text
        .lines()
        .find_map(|line| line.strip_prefix(KEY))
        .map(scalar)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            Error::manifest(
                &path,
                format!(
                    "no top-level `{KEY}` line. It is the published site's address and the \
                     only place it is written down, so `policy.site_base` cannot be emitted \
                     without it. Note the scan is deliberately top-level: an indented \
                     `site_url:` inside a plugin's options is that plugin's setting, not the \
                     site's."
                ),
            )
        })?;

    Ok(if value.ends_with('/') {
        value
    } else {
        // `policy.rust_unreleased` concatenates `{site_base}{version}` directly, so a
        // missing slash would quietly produce `…/atunedev/api/rust/…`.
        format!("{value}/")
    })
}

/// One YAML scalar's value, read from the text after its key.
///
/// The scan used to `trim().trim_matches(['"', '\''])`, which is right for a bare
/// or a quoted value and wrong for a commented one: `site_url: https://… # the
/// published base` yielded the URL *with the comment attached*, and bakes that
/// string into `policy.site_base` and thus into every self-hosted Rust link the
/// moment somebody runs `--mode write`. Nothing downstream could see it —
/// `check-api-links` resolves against the rustdoc tree rather than against the
/// site, and an external URL is invisible to `mkdocs --strict`. The
/// option is documented in `mkdocs.yml` today with the comment *above* the key,
/// which is exactly why the bug was latent: moving it to the end of the line is an
/// ordinary edit.
///
/// Two YAML rules, and no more than these two:
///
/// - a quoted scalar ends at its closing quote, so a `#` inside it is data;
/// - in an unquoted scalar a `#` opens a comment only when a space or tab precedes
/// it. A `#` that does not — the fragment in
///   `…/page/#anchor` — is part of the value.
fn scalar(raw: &str) -> String {
    let text = raw.trim();
    for quote in ['"', '\''] {
        if let Some(rest) = text.strip_prefix(quote) {
            return rest.find(quote).map_or_else(
                // An unterminated quote is not a scalar this scan can read; hand
                // back what is there and let the emptiness check or the caller's
                // own validation speak, rather than inventing a value.
                || rest.to_owned(),
                |end| rest[..end].to_owned(),
            );
        }
    }
    let comment = text
        .char_indices()
        .find(|&(at, character)| character == '#' && text[..at].ends_with([' ', '\t']))
        .map(|(at, _)| at);
    match comment {
        Some(at) => text[..at].trim_end().to_owned(),
        None => text.to_owned(),
    }
}

/// The banner, the policy block — the rule as data — and the three sections.
fn render_yaml(
    crates: &BTreeMap<String, bool>,
    rust: &BTreeMap<String, String>,
    python: &BTreeMap<String, String>,
    cli: &BTreeMap<String, String>,
) -> Result<String> {
    let mut out = String::new();
    out.push_str(
        "# @generated by `cargo dev generate-all --mode write` — do not edit by hand.\n\
         #\n\
         # The checked API-link map. A documentation page never spells a\n\
         # reference URL: it names a symbol, `docs/_build/macros.py` resolves it\n\
         # here, and `cargo dev generate-all --mode check` fails on an identifier\n\
         # the API no longer carries.\n\
         #\n\
         # `rust:` values are paths inside a rustdoc tree, resolved through `policy`\n\
         # below. `python:` and `cli:` values are `<page>#<anchor>` pairs inside this\n\
         # site, resolved page-relative — which means `mkdocs build --strict`\n\
         # validates every one of them through `validation.links.anchors`.\n\
         #\n\
         # Rust *members* are deliberately absent: rustdoc's member anchors differ by\n\
         # kind and none of them is derivable from the facade's re-export lists, so a\n\
         # member key would be a guessed anchor. Python members are present because\n\
         # `mkdocstrings` mints one anchor each and the build checks them.\n\
         #\n\
         # A name that is two items carries no bare key. `atune::Space` is the `Space`\n\
         # trait and the `Space` derive macro, and rustdoc writes a page for each, so\n\
         # the map holds `trait@atune::Space` and `derive@atune::Space` — rustdoc's own\n\
         # disambiguator syntax — and a page that names the ambiguous spelling fails.\n\
         \n",
    );
    out.push_str("schema: 1\n\n");

    out.push_str(
        "# Rust-link policy, as data rather than as an answer: a symbol from\n\
         # a published crate, on a released site version, goes to docs.rs; everything\n\
         # else goes to that version's own `/api/rust/`, which is built for every site\n\
         # version so that the `publish = false` crates have a reference at all.\n\
         # Nothing is released yet, so `dev` is the only version and every Rust link is\n\
         # self-hosted today — publishing changes which branch the resolver takes, not a\n\
         # byte of this file. The crate of a `rust:` path is its first segment, which is\n\
         # how the resolver decides which list a symbol is on.\n\
         #\n\
         # `site_base` is read from `mkdocs.yml`'s `site_url` when this file is\n\
         # generated, and it is here rather than read live for a measured reason:\n\
         # `mike` rewrites `site_url` to include the version before running\n\
         # `mkdocs build`, so a resolver that read the live value and then appended the\n\
         # version emitted it twice — every self-hosted Rust link on the deployed site\n\
         # was a 404, while every local build was correct. The base belongs to the\n\
         # policy; the version belongs to the template.\n\
         policy:\n",
    );
    out.push_str("  version_env: ATUNE_DOCS_VERSION\n");
    out.push_str("  unreleased_version: dev\n");
    out.push_str("  site_base: \"");
    out.push_str(&site_base()?);
    out.push_str("\"\n");
    out.push_str("  rust_released: \"https://docs.rs/{crate}/{version}/{path}\"\n");
    out.push_str("  rust_unreleased: \"{site_base}{version}/api/rust/{path}\"\n");
    out.push_str("  page_link: \"{relative}{page}#{anchor}\"\n");
    render_crate_list(&mut out, "published_crates", crates, true);
    render_crate_list(&mut out, "unpublished_crates", crates, false);
    out.push('\n');

    render_section(
        &mut out,
        "rust",
        &[
            "The facade's own re-export lists (`crates/atune/src/lib.rs`), one entry per",
            "exported item, valued by its page inside a rustdoc tree.",
        ],
        rust,
    );
    render_section(
        &mut out,
        "python",
        &[
            "The live `atune` module's `__all__` and its classes' members, read through",
            "the embedded interpreter — no wheel.",
        ],
        python,
    );
    render_section(
        &mut out,
        "cli",
        &["`atune_cli::Cli::command()`, the same clap tree the `cli` generator walks."],
        cli,
    );
    Ok(out)
}

/// One `published_crates:` / `unpublished_crates:` list.
fn render_crate_list(
    out: &mut String,
    key: &str,
    crates: &BTreeMap<String, bool>,
    published: bool,
) {
    let _ = writeln!(out, "  {key}:");
    for name in crates
        .iter()
        .filter(|(_, is_published)| **is_published == published)
        .map(|(name, _)| name)
    {
        let _ = writeln!(out, "    - {name}");
    }
}

/// One symbol section, with the sentence saying where it came from.
fn render_section(out: &mut String, key: &str, lead: &[&str], symbols: &BTreeMap<String, String>) {
    for line in lead {
        let _ = writeln!(out, "# {line}");
    }
    let _ = writeln!(out, "{key}:");
    for (symbol, target) in symbols {
        let _ = writeln!(out, "  \"{symbol}\": \"{target}\"");
    }
    out.push('\n');
}

/// Wraps a message as this generator's fail-closed error.
fn unclassifiable(detail: String) -> Error {
    Error::unclassifiable(GENERATOR, detail)
}

#[cfg(test)]
mod tests {
    use super::{ApiLinks, site_base, workspace_crates};
    use crate::generated_doc::{Framing, GeneratedDoc};

    #[test]
    fn the_publish_key_decides_which_list_a_crate_is_on() {
        let crates = workspace_crates().unwrap();
        for published in ["atune", "atune_core", "atune_cli", "atune_derive"] {
            assert_eq!(crates.get(published), Some(&true), "{published}");
        }
        // A prose list once named four `publish = false` crates. There are seven,
        // which is why the map reads the manifests instead of the prose.
        let unpublished: Vec<&str> = crates
            .iter()
            .filter(|(_, published)| !**published)
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(
            unpublished,
            [
                "atune_bench",
                "atune_dev",
                "atune_gui",
                "atune_plugin_example",
                "atune_py",
                "atune_showcase",
            ]
        );
    }

    #[test]
    fn the_python_half_needs_no_wheel_and_carries_members() {
        // This generator was once recorded as needing a built wheel. It does
        // not: the module is imported in-process, exactly as `pystub` does it.
        let rendered = ApiLinks.render().unwrap();
        for expected in [
            "\"atune.Study\": \"api/python.md#atune.Study\"",
            "\"atune.Study.optimize\": \"api/python.md#atune.Study.optimize\"",
            "\"atune.create_study\": \"api/python.md#atune.create_study\"",
            // A `#[new]` constructor is documented on its class's heading.
            "\"atune.OnlineTuner.__init__\": \"api/python.md#atune.OnlineTuner\"",
            "\"atune.samplers.Tpe\": \"api/python.md#atunesamplers\"",
            "\"atune.schedulers.Asha\": \"api/python.md#atuneschedulers\"",
        ] {
            assert!(rendered.contains(expected), "{expected} missing");
        }
    }

    #[test]
    fn the_rendered_file_is_a_whole_file_output_with_a_banner() {
        assert_eq!(ApiLinks.framing(), Framing::WholeFile);
        let rendered = ApiLinks.render().unwrap();
        assert!(rendered.starts_with("# @generated by `cargo dev generate-all --mode write`"));
        assert!(rendered.contains("\n  published_crates:\n    - atune\n"));
        assert!(rendered.contains("rust_released: \"https://docs.rs/{crate}/{version}/{path}\""));
        // The policy is the rule, and the rule mentions both branches.
        assert!(rendered.contains("rust_unreleased: \"{site_base}{version}/api/rust/{path}\""));
    }

    #[test]
    fn the_site_base_is_read_from_mkdocs_and_ends_in_a_slash() {
        // The self-hosted template concatenates `{site_base}{version}`, so a
        // base without a trailing slash silently produces `…/atunedev/api/rust/…`.
        let base = site_base().expect("mkdocs.yml carries a site_url");
        assert!(base.ends_with('/'), "{base} must end in a slash");
        assert!(base.starts_with("https://"), "{base} must be absolute");
        assert!(
            !base.contains("/dev/"),
            "{base} must carry no version segment"
        );
    }

    #[test]
    fn the_map_carries_the_base_rather_than_naming_the_live_config() {
        // The regression: the resolver read `site_url` live, `mike`
        // rewrites that value to include the version before building, and the
        // version was then emitted twice. Whatever else changes about the policy
        // block, `site_url` must not come back as a template variable.
        let rendered = ApiLinks.render().unwrap();
        assert!(rendered.contains(&format!("site_base: \"{}\"", site_base().unwrap())));
        assert!(
            !rendered.contains("{site_url}"),
            "the policy must not interpolate a value `mike` mutates"
        );
    }

    #[test]
    fn a_yaml_inline_comment_is_not_part_of_the_site_base() {
        // The scan was `trim().trim_matches(['"', '\''])`, which is right for a bare
        // or a quoted value and wrong for a commented one — and bakes whatever
        // it returns into `policy.site_base` and thus into every self-hosted Rust
        // link, on a green `--mode write`. The comment sits above the key
        // in `mkdocs.yml` today, so moving it to the end of the line is an ordinary
        // edit and would have been a silent one.
        let base = "https://andrejorsula.github.io/atune/";
        assert_eq!(
            super::scalar(&format!(" {base} # the published base")),
            base
        );
        assert_eq!(super::scalar(&format!("\t{base}\t# and a tab")), base);
        assert_eq!(super::scalar(&format!(" \"{base}\" # quoted")), base);
        assert_eq!(super::scalar(&format!(" '{base}' # single")), base);
        assert_eq!(super::scalar(&format!(" {base}")), base);
        // A `#` with no space before it is data, not a comment (YAML 1.2 §6.6) —
        // which is what a URL fragment is.
        assert_eq!(
            super::scalar(" https://x/page/#anchor"),
            "https://x/page/#anchor"
        );
        // …and one inside quotes is data whatever precedes it.
        assert_eq!(super::scalar(" \"https://x/ #y\""), "https://x/ #y");
    }

    #[test]
    fn the_live_config_survives_the_scalar_reader() {
        // The measurement that matters: `mkdocs.yml` as it stands parses to a bare
        // URL with a trailing slash and nothing else.
        let base = site_base().unwrap();
        assert!(base.starts_with("https://"), "{base}");
        assert!(base.ends_with('/'), "{base}");
        assert!(!base.contains('#'), "{base}");
        assert!(!base.contains(char::is_whitespace), "{base}");
    }
}
