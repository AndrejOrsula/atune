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
//! [`Sources::public_scopes`] holds every module scope with a `pub` chain all the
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

use crate::error::{Error, Result};
use crate::generated_doc::{Framing, GeneratedDoc, repo_root};
use crate::rust_source::{self, SourceFile};
use clap::{Command, CommandFactory};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use syn::{Attribute, Item, ItemUse, Meta, UseTree};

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
// The Rust half
// ---------------------------------------------------------------------------

/// What rustdoc calls an item, which is what its file is named after.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    /// A module: a directory with an `index.html`.
    Module,
    /// `struct.Name.html`.
    Struct,
    /// `enum.Name.html`.
    Enum,
    /// `union.Name.html`.
    Union,
    /// `trait.Name.html`.
    Trait,
    /// `traitalias.Name.html`.
    TraitAlias,
    /// `type.Name.html`.
    Type,
    /// `fn.name.html`.
    Fn,
    /// `constant.NAME.html`.
    Const,
    /// `static.NAME.html`.
    Static,
    /// `macro.name.html`.
    Macro,
    /// `attr.name.html`.
    Attr,
    /// `derive.Name.html`.
    Derive,
}

impl Kind {
    /// The rustdoc file, relative to the module directory that holds it.
    fn page(self, name: &str) -> String {
        match self {
            Self::Module => format!("{name}/index.html"),
            Self::Struct => format!("struct.{name}.html"),
            Self::Enum => format!("enum.{name}.html"),
            Self::Union => format!("union.{name}.html"),
            Self::Trait => format!("trait.{name}.html"),
            Self::TraitAlias => format!("traitalias.{name}.html"),
            Self::Type => format!("type.{name}.html"),
            Self::Fn => format!("fn.{name}.html"),
            Self::Const => format!("constant.{name}.html"),
            Self::Static => format!("static.{name}.html"),
            Self::Macro => format!("macro.{name}.html"),
            Self::Attr => format!("attr.{name}.html"),
            Self::Derive => format!("derive.{name}.html"),
        }
    }

    /// Rustdoc's own disambiguator prefix, used when one path names two items.
    fn disambiguator(self) -> &'static str {
        match self {
            Self::Module => "mod",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Union => "union",
            Self::Trait | Self::TraitAlias => "trait",
            Self::Type => "type",
            Self::Fn => "fn",
            Self::Const => "const",
            Self::Static => "static",
            Self::Macro => "macro",
            Self::Attr => "attr",
            Self::Derive => "derive",
        }
    }
}

/// One re-exported leaf: the public name and the source it was re-exported from.
#[derive(Debug, Clone)]
struct Leaf {
    /// The name as the re-exporting module spells it.
    name: String,
    /// The path it came from — `atune_core::sampler`, `crate::gp`, `atune_derive`.
    from: String,
    /// The name in the source module; differs from [`name`](Self::name) for `as`.
    source_name: String,
    /// Whether this re-export is hidden from rustdoc.
    hidden: bool,
    /// Whether this re-export explicitly asks rustdoc to inline its source.
    inline: bool,
}

/// One source re-export, retained so a later re-export can be followed.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Reexport {
    /// The source module path.
    from: String,
    /// The source name, which may differ from the exported name after `as`.
    source_name: String,
    /// Whether this intermediate re-export carries `#[doc(hidden)]`.
    hidden: bool,
    /// Whether this intermediate re-export explicitly asks rustdoc to inline it.
    inline: bool,
}

/// The workspace's own sources, indexed for kind resolution.
#[derive(Debug)]
struct Sources {
    /// Every `pub` item declaration, as `(file, name) → kinds`.
    ///
    /// Keyed by file so a lookup can be narrowed to a re-export's own scope:
    /// `Cursor` is a storage cursor *and* a study cursor, and the two have
    /// different pages.
    declared: BTreeMap<(String, String), BTreeSet<Kind>>,
    /// Public declarations that rustdoc hides with `#[doc(hidden)]`.
    ///
    /// Hidden declarations stay indexed for resolving an explicitly inlined
    /// public re-export, but never become map entries on their own.
    hidden_declarations: BTreeSet<(String, String)>,
    /// Every `pub use` leaf, as `(file, name) → source path`, for following a
    /// re-export of a re-export.
    reexported: BTreeMap<(String, String), BTreeSet<Reexport>>,
    /// Every workspace crate name, so a path's first segment can be classified as
    /// a crate rather than a module.
    crates: BTreeSet<String>,
    /// Every module source scope that a **public path reaches** from its crate's
    /// root — `crates/atune/src/gp` yes, `crates/atune/src/gp/kernel` no, because
    /// that one is `mod kernel;`.
    ///
    /// This is the distinction rustdoc's inline-versus-link rule turns on, and
    /// "every module on the way is `pub`" is the whole of it: `pub use
    /// crate::gp::GpEi` keeps its page at `atune/gp/`, while `pub use
    /// open_storage::open_storage` out of a private module is inlined at the crate
    /// root. Measured the same way `check-api-links` measures it from the other
    /// side — rustdoc writes a module's `index.html` only for a module a public
    /// path reaches, and the two answers agree on every module of this workspace.
    public_scopes: BTreeSet<String>,
    /// Every indexed source file, so a scope can be tested for existence.
    files: BTreeSet<String>,
}

/// A module whose members have not been mapped yet.
///
/// The walk is breadth-first over modules rather than a recursion over files,
/// because a module's *source* and its *documented location* move independently: a
/// cross-crate re-export puts `atune_core`'s `storage::conformance` at
/// `atune/storage/conformance/`, and every member found in the former belongs under
/// the latter. Carrying all three coordinates is what keeps those from being
/// confused.
#[derive(Debug, Clone)]
struct Pending {
    /// The symbol prefix its members' keys carry — `atune::storage::conformance`.
    key: String,
    /// The doc directory its members' pages sit in — `atune/storage/conformance`.
    doc_dir: String,
    /// The source scope its members are declared in —
    /// `crates/atune_core/src/storage/conformance`.
    scope: String,
}

/// The Rust walk's running state.
struct Walk<'a> {
    /// Every indexed declaration and re-export, plus the public-scope set.
    sources: &'a Sources,
    /// Every parsed file, by repository-relative path, for walking a module body.
    files: BTreeMap<&'a str, &'a SourceFile>,
    /// A symbol can be two items at once — `atune::Space` is the `Space` trait and
    /// the `Space` derive macro, and rustdoc writes both `trait.Space.html` and
    /// `derive.Space.html`. Collected as a multimap so the collision is visible,
    /// then split into disambiguated keys.
    collected: BTreeMap<String, BTreeSet<(Kind, String)>>,
    /// Every unresolved name, not the first: a developer who has just moved a
    /// module wants the whole list, and a generator that stops at the first makes
    /// the second look like a new regression (the rule `generate_all::run` already
    /// follows across generators).
    unresolved: Vec<String>,
    /// Modules found but not yet walked.
    queue: Vec<Pending>,
    /// Module keys already walked, so a module reachable by two paths — or a
    /// cyclic `pub use` — is walked once instead of forever.
    walked: BTreeSet<String>,
}

/// Every Rust symbol the guide may name, as `atune::…` → rustdoc path.
fn rust_symbols(crates: &BTreeMap<String, bool>) -> Result<BTreeMap<String, String>> {
    let facade = rust_source::walk(GENERATOR, FACADE)?;
    let core = rust_source::walk(GENERATOR, CORE)?;
    let derive = rust_source::walk(GENERATOR, DERIVE)?;
    let groups: [&Vec<SourceFile>; 3] = [&facade, &core, &derive];
    let lib = facade
        .iter()
        .find(|file| file.path == FACADE_LIB)
        .ok_or_else(|| {
            unclassifiable(format!(
                "{FACADE_LIB} is missing, so the facade has no re-export lists"
            ))
        })?;

    let sources = Sources::index(&groups, crates.keys().cloned().collect());
    let mut walk = Walk {
        sources: &sources,
        files: groups
            .iter()
            .copied()
            .flatten()
            .map(|file| (file.path.as_str(), file))
            .collect(),
        collected: BTreeMap::new(),
        unresolved: Vec::new(),
        queue: Vec::new(),
        walked: BTreeSet::new(),
    };

    // Every crate's own root page. `/api/rust/` publishes every tree it builds
    // so `atune_gui`'s root is as linkable as the facade's — and until these
    // existed, `docs/api/rust.md` had to spell four `https://docs.rs/<crate>` URLs
    // by hand, which breaks the crate-linking rule on the one page about the Rust reference.
    for name in crates_with_own_tree(crates)? {
        insert(
            &mut walk.collected,
            name.clone(),
            Kind::Module,
            format!("{name}/index.html"),
        );
    }

    walk.module(FACADE_LIB, FACADE_CRATE, FACADE_CRATE, &lib.file.items);
    while let Some(pending) = walk.queue.pop() {
        walk.pending(&pending);
    }

    if !walk.unresolved.is_empty() {
        return Err(unclassifiable(format!(
            "{} facade export(s) could not be resolved to a rustdoc page, and a guessed page is a \
             dead link:\n  {}",
            walk.unresolved.len(),
            walk.unresolved.join("\n  ")
        )));
    }
    Ok(disambiguate(walk.collected))
}

impl Walk<'_> {
    /// Maps every public item a module body declares or re-exports.
    ///
    /// `reference` is the file the body is written in — which is what a relative
    /// `pub use` path is resolved against. `key` and `doc_dir` are the module's
    /// symbol prefix and documented directory.
    fn module(&mut self, reference: &str, key: &str, doc_dir: &str, items: &[Item]) {
        for item in items {
            if is_doc_hidden_item(item) {
                continue;
            }
            match item {
                Item::Mod(module) => self.submodule(reference, key, doc_dir, module),
                Item::Use(use_item) => {
                    let mut flat = Vec::new();
                    collect_leaves(use_item, &mut flat);
                    for leaf in flat {
                        self.leaf(reference, key, doc_dir, &leaf);
                    }
                }
                _ => {
                    for (name, kind) in item_kinds(item) {
                        self.declaration(reference, key, doc_dir, &name, kind);
                    }
                }
            }
        }
        // Items a `macro_rules!` expansion declares, which no parse of the source
        // can see as items: `crates/atune_core/src/id.rs`'s four `define_id!`
        // invocations are the case.
        let borrowed: Vec<&Item> = items
            .iter()
            .filter(|item| !is_doc_hidden_item(item))
            .collect();
        for (name, kind) in macro_declared(&borrowed) {
            self.declaration(reference, key, doc_dir, &name, kind);
        }
    }

    /// Files one declaration under the key and page that actually name it.
    ///
    /// Almost always the enclosing module's — except for a **macro**, which Rust
    /// exports from the crate *root* however deeply it is written:
    /// `#[macro_export] macro_rules! storage_conformance_tests` sits in
    /// `atune_core::storage::conformance` and its only valid path is
    /// `atune_core::storage_conformance_tests`, with its page at
    /// `atune_core/macro.storage_conformance_tests.html`. The same holds for a proc
    /// macro, whose crate exports every macro at its root. Found by
    /// `check-api-links`, which is exactly the class of mistake it exists to catch —
    /// and it is the other half of an earlier defect, where the facade's
    /// `conformance` feature doc promised `atune::storage_conformance_tests!` and
    /// that path did not resolve either.
    fn declaration(&mut self, reference: &str, key: &str, doc_dir: &str, name: &str, kind: Kind) {
        let (key, doc_dir) = match kind {
            Kind::Macro | Kind::Attr | Kind::Derive => {
                let root = crate_root_of(reference);
                (doc_dir_of(root).replace('/', "::"), doc_dir_of(root))
            }
            _ => (key.to_owned(), doc_dir.to_owned()),
        };
        insert(
            &mut self.collected,
            format!("{key}::{name}"),
            kind,
            join(&doc_dir, &kind.page(name)),
        );
    }

    /// Records a `pub mod`, then walks it — inline bodies here, files via the queue.
    fn submodule(&mut self, reference: &str, key: &str, doc_dir: &str, module: &syn::ItemMod) {
        if !is_public(&module.vis)
            || rust_source::is_test_gated(&module.attrs)
            || is_doc_hidden(&module.attrs)
        {
            return;
        }
        let name = module.ident.to_string();
        let child_key = format!("{key}::{name}");
        let child_dir = join(doc_dir, &Kind::Module.page(&name));
        insert(
            &mut self.collected,
            child_key.clone(),
            Kind::Module,
            child_dir.clone(),
        );
        // The directory the page lives in, without the `/index.html` the map holds.
        let child_dir = join(doc_dir, &name);
        if let Some((_, inner)) = &module.content {
            // The prelude's members are `atune::*` by construction, so its own
            // names are reached under their crate-root keys (see the module docs).
            if child_key == format!("{FACADE_CRATE}::{PRELUDE}") {
                return;
            }
            let inner = inner.clone();
            self.module(reference, &child_key, &child_dir, &inner);
            return;
        }
        self.enqueue(
            child_key,
            child_dir,
            format!("{}/{name}", module_dir_of(reference)),
        );
    }

    /// Resolves one re-exported leaf and files it, or records why it could not be.
    fn leaf(&mut self, reference: &str, key: &str, doc_dir: &str, leaf: &Leaf) {
        if leaf.hidden {
            return;
        }
        let key = format!("{key}::{}", leaf.name);
        // Rustdoc omits a re-export of a hidden declaration unless the
        // re-export explicitly asks for inline documentation. Keep hidden
        // declarations in `Sources` so that this decision can be made without
        // inventing a page for them.
        if !(leaf.inline || leaf.from.is_empty() && self.sources.crates.contains(&leaf.source_name))
        {
            match self
                .sources
                .is_hidden(reference, &leaf.from, &leaf.source_name, MAX_HOPS)
            {
                Ok(true) => return,
                Err(detail) => {
                    self.unresolved.push(format!("`{key}` — {detail}"));
                    return;
                }
                Ok(false) => {}
            }
        }
        match self.resolve(reference, doc_dir, leaf) {
            Ok((directory, kind, page_name)) => {
                insert(
                    &mut self.collected,
                    key.clone(),
                    kind,
                    join(&directory, &kind.page(&page_name)),
                );
                // A re-exported *module* carries members of its own, and they belong
                // under the directory the module was resolved to rather than under
                // wherever it was declared.
                if let (Kind::Module, Some(scope)) =
                    (kind, self.sources.scope_of(reference, &leaf.from))
                {
                    self.enqueue(
                        key,
                        join(&directory, &page_name),
                        format!("{scope}/{}", leaf.source_name),
                    );
                }
            }
            Err(detail) => self.unresolved.push(format!("`{key}` — {detail}")),
        }
    }

    /// Queues a module for walking, once.
    fn enqueue(&mut self, key: String, doc_dir: String, scope: String) {
        if self.walked.insert(key.clone()) {
            self.queue.push(Pending {
                key,
                doc_dir,
                scope,
            });
        }
    }

    /// Walks a queued module's own source file.
    ///
    /// A module is either `<scope>.rs` or `<scope>/mod.rs`, and both spellings are
    /// in this workspace. A scope with neither is **not** an error: an inline
    /// module's members were walked at its declaration, and a re-exported module
    /// from outside the three indexed crates has no file here to read.
    fn pending(&mut self, pending: &Pending) {
        let Some(file) = module_file(&self.files, &pending.scope) else {
            return;
        };
        let items = file.file.items.clone();
        let path = file.path.clone();
        self.module(&path, &pending.key, &pending.doc_dir, &items);
    }

    /// Where a re-exported leaf's rustdoc page lives, what kind of item it is,
    /// and which name rustdoc gave the page.
    ///
    /// # Errors
    ///
    /// The sentence to report when the leaf's declaration cannot be followed, or
    /// when two declarations of the name under one scope disagree about its kind. A
    /// kind decides the file name, so a guess would be a dead link. Returned as a
    /// detail rather than as an [`Error`] so the caller can collect every one.
    fn resolve(
        &self,
        reference: &str,
        here: &str,
        leaf: &Leaf,
    ) -> core::result::Result<(String, Kind, String), String> {
        // A bare `pub use atune_core;` re-exports a whole crate: its pages are the
        // crate's own tree, not the re-exporting one's.
        if leaf.from.is_empty() {
            return if self.sources.crates.contains(&leaf.name) {
                Ok((String::new(), Kind::Module, leaf.name.clone()))
            } else {
                Err(format!(
                    "`{}` is re-exported with no path, so it should be a crate, and no workspace \
                     crate has that name",
                    leaf.name
                ))
            };
        }

        let kind = self
            .sources
            .kind(reference, &leaf.from, &leaf.source_name, MAX_HOPS)?;
        // Rustdoc leaves the page at the declaration site when the original path is
        // publicly reachable, and inlines it at the re-export when it is not. Every
        // cross-crate re-export is inlined; a same-crate one depends on whether
        // *every* module on the way to it is `pub`.
        let (directory, page_name) = if leaf.inline {
            (here.to_owned(), leaf.name.clone())
        } else {
            match self.sources.same_crate_scope(reference, &leaf.from) {
                Some(scope) if self.sources.public_scopes.contains(&scope) => self
                    .sources
                    .page_target(reference, &leaf.from, &leaf.source_name, MAX_HOPS)?,
                _ => (here.to_owned(), leaf.name.clone()),
            }
        };
        Ok((directory, kind, page_name))
    }
}

/// Every module source scope a public path reaches, per indexed crate.
///
/// Breadth-first from each crate root, because reachability is transitive and
/// asymmetric: `pub mod a { mod b; }` makes `a` reachable and `a::b` not, while
/// `mod a { pub mod b; }` makes neither. A crate root is reachable by definition —
/// it is what `crate::` names.
fn public_scopes(groups: &[&Vec<SourceFile>]) -> BTreeSet<String> {
    let files: BTreeMap<&str, &SourceFile> = groups
        .iter()
        .copied()
        .flatten()
        .map(|file| (file.path.as_str(), file))
        .collect();

    let mut reachable: BTreeSet<String> = BTreeSet::new();
    let mut frontier: Vec<String> = Vec::new();
    for path in files.keys() {
        if path.ends_with("/lib.rs") {
            let root = module_dir_of(path);
            if reachable.insert(root.clone()) {
                frontier.push(root);
            }
        }
    }

    while let Some(scope) = frontier.pop() {
        let Some(file) = module_file(&files, &scope) else {
            continue;
        };
        for name in public_module_names(&file.file.items, &scope) {
            if reachable.insert(name.clone()) {
                frontier.push(name);
            }
        }
    }
    reachable
}

/// The source file a module scope's items are written in.
///
/// Three spellings, and the third is easy to forget: a module is `<scope>.rs` or
/// `<scope>/mod.rs`, and a **crate root** is `<scope>/lib.rs`. Omitting the last
/// one leaves every crate root childless, which silently empties
/// [`Sources::public_scopes`] and turns every same-crate re-export into an inlined
/// one.
fn module_file<'a>(files: &BTreeMap<&str, &'a SourceFile>, scope: &str) -> Option<&'a SourceFile> {
    [
        format!("{scope}.rs"),
        format!("{scope}/mod.rs"),
        format!("{scope}/lib.rs"),
    ]
    .iter()
    .find_map(|path| files.get(path.as_str()).copied())
}

/// The scopes of the `pub mod` declarations reachable from one module body.
///
/// Recurses through **inline** `pub mod` bodies, whose submodule files live under
/// the inline module's own directory: `pub mod a { mod b; }` in `lib.rs` looks for
/// `src/a/b.rs`, so the scope path grows even though the file does not change.
fn public_module_names(items: &[Item], scope: &str) -> Vec<String> {
    let mut found = Vec::new();
    for item in items {
        let Item::Mod(module) = item else {
            continue;
        };
        if !is_public(&module.vis)
            || rust_source::is_test_gated(&module.attrs)
            || is_doc_hidden(&module.attrs)
        {
            continue;
        }
        let child = format!("{scope}/{}", module.ident);
        match &module.content {
            Some((_, inner)) => found.extend(public_module_names(inner, &child)),
            None => found.push(child),
        }
    }
    found
}

/// The doc directory a source scope's pages sit in.
///
/// `crates/atune/src/gp` → `atune/gp`, `crates/atune/src` → `atune`. The crate's
/// own name is the first path segment of every page in its tree, which is what
/// [`check_crates_cover_rust`] reads to validate Rustdoc coverage.
fn doc_dir_of(scope: &str) -> String {
    let trimmed = scope.trim_start_matches(&format!("{CRATES_DIR}/"));
    match trimmed.split_once("/src") {
        Some((crate_name, rest)) => format!("{crate_name}{rest}"),
        None => trimmed.to_owned(),
    }
}

/// The directory a file's own submodules live in.
///
/// `lib.rs` and `mod.rs` are their containing directory; `foo.rs` is `foo/`. This
/// is what a **relative** `pub use` path is resolved against, and getting it wrong
/// was a latent bug: `pub use gp::TvGp;` inside
/// `crates/atune/src/pb2/mod.rs` means `crate::pb2::gp::TvGp`, not `crate::gp`.
fn module_dir_of(path: &str) -> String {
    match path.rsplit_once('/') {
        Some((directory, "lib.rs" | "mod.rs" | "main.rs")) => directory.to_owned(),
        Some((directory, file)) => format!("{directory}/{}", file.trim_end_matches(".rs")),
        None => path.trim_end_matches(".rs").to_owned(),
    }
}

/// A rustdoc page path, under a module directory or at a tree's own root.
///
/// A re-exported *crate* has no enclosing directory — `pub use atune_core;` is
/// `atune_core/index.html`, the root of that crate's own tree — and the separator
/// has to be dropped rather than emitted, because the leading `/` of an
/// absolute-looking path would make the crate segment empty and
/// [`check_crates_cover_rust`] unable to classify it.
fn join(directory: &str, page: &str) -> String {
    if directory.is_empty() {
        page.to_owned()
    } else {
        format!("{directory}/{page}")
    }
}

/// Records one symbol's page under its key.
fn insert(
    collected: &mut BTreeMap<String, BTreeSet<(Kind, String)>>,
    key: String,
    kind: Kind,
    page: String,
) {
    collected.entry(key).or_default().insert((kind, page));
}

/// Flattens a multimap into the map the file carries.
///
/// A key with one item keeps its bare spelling. A key with several gets one entry
/// per item under rustdoc's own disambiguator syntax (`trait@atune::Space`) and
/// **no** bare entry, so a page that names the ambiguous spelling fails in the
/// macro with both alternatives rather than silently linking to whichever item
/// sorted first.
fn disambiguate(collected: BTreeMap<String, BTreeSet<(Kind, String)>>) -> BTreeMap<String, String> {
    let mut resolved = BTreeMap::new();
    for (key, items) in collected {
        if let [(_, page)] = items.iter().collect::<Vec<_>>().as_slice() {
            resolved.insert(key, (*page).clone());
            continue;
        }
        for (kind, page) in &items {
            resolved.insert(format!("{}@{key}", kind.disambiguator()), page.clone());
        }
    }
    resolved
}

/// Is this visibility a bare `pub`?
fn is_public(vis: &syn::Visibility) -> bool {
    matches!(vis, syn::Visibility::Public(_))
}

/// Flattens one `pub use` into its leaf names, keeping the path each came from.
fn collect_leaves(use_item: &ItemUse, into: &mut Vec<Leaf>) {
    if !is_public(&use_item.vis) {
        return;
    }
    let hidden = is_doc_hidden(&use_item.attrs);
    let inline = is_doc_inline(&use_item.attrs);
    walk_use_tree(&use_item.tree, String::new(), hidden, inline, into);
}

/// Walks a `use` tree, accumulating the module path as it descends.
fn walk_use_tree(tree: &UseTree, prefix: String, hidden: bool, inline: bool, into: &mut Vec<Leaf>) {
    match tree {
        UseTree::Path(path) => {
            let next = if prefix.is_empty() {
                path.ident.to_string()
            } else {
                format!("{prefix}::{}", path.ident)
            };
            walk_use_tree(&path.tree, next, hidden, inline, into);
        }
        UseTree::Group(group) => {
            for item in &group.items {
                walk_use_tree(item, prefix.clone(), hidden, inline, into);
            }
        }
        UseTree::Name(name) => into.push(Leaf {
            name: name.ident.to_string(),
            source_name: name.ident.to_string(),
            from: prefix,
            hidden,
            inline,
        }),
        UseTree::Rename(rename) => into.push(Leaf {
            name: rename.rename.to_string(),
            source_name: rename.ident.to_string(),
            from: prefix,
            hidden,
            inline,
        }),
        // A glob re-exports an unknown set, so nothing can be mapped from it. The
        // facade has none; if one appears, the names it brings in are simply
        // absent from the map and a page naming one fails in the macro.
        UseTree::Glob(_) => {}
    }
}

impl Sources {
    /// Indexes every declaration and every `pub use` in the given crates.
    fn index(groups: &[&Vec<SourceFile>], crates: BTreeSet<String>) -> Self {
        let mut declared: BTreeMap<(String, String), BTreeSet<Kind>> = BTreeMap::new();
        let mut hidden_declarations: BTreeSet<(String, String)> = BTreeSet::new();
        let mut reexported: BTreeMap<(String, String), BTreeSet<Reexport>> = BTreeMap::new();
        for file in groups.iter().copied().flatten() {
            let items = rust_source::items(&file.file);
            for item in &items {
                let hidden = is_doc_hidden_item(item);
                for (name, kind) in item_kinds(item) {
                    if hidden {
                        hidden_declarations.insert((file.path.clone(), name.clone()));
                    }
                    declared
                        .entry((file.path.clone(), name))
                        .or_default()
                        .insert(kind);
                }
                if let Item::Use(use_item) = item {
                    let mut flat = Vec::new();
                    collect_leaves(use_item, &mut flat);
                    for leaf in flat {
                        if leaf.from.is_empty() {
                            continue;
                        }
                        reexported
                            .entry((file.path.clone(), leaf.name))
                            .or_default()
                            .insert(Reexport {
                                from: leaf.from,
                                source_name: leaf.source_name,
                                hidden: leaf.hidden,
                                inline: leaf.inline,
                            });
                    }
                }
            }
            for (name, kind) in macro_declared(&items) {
                declared
                    .entry((file.path.clone(), name))
                    .or_default()
                    .insert(kind);
            }
        }
        let files: BTreeSet<String> = groups
            .iter()
            .copied()
            .flatten()
            .map(|file| file.path.clone())
            .collect();
        let public_scopes = public_scopes(groups);
        Self {
            declared,
            hidden_declarations,
            reexported,
            crates,
            public_scopes,
            files,
        }
    }

    /// Does any indexed source file lie in this module scope?
    ///
    /// The test that separates a relative `pub use` path from an external crate's.
    fn has_scope(&self, scope: &str) -> bool {
        self.files.iter().any(|path| in_scope(path, scope))
    }

    /// The source scope a **same-crate** re-export path names, or `None` when the
    /// path names another crate.
    ///
    /// Distinct from [`Sources::scope_of`], which resolves *any* path it can: this
    /// answers only the question rustdoc's rule asks — "is the original in this
    /// crate, and if so, where?" — because a cross-crate re-export is inlined
    /// whether or not its original is public.
    fn same_crate_scope(&self, reference: &str, from: &str) -> Option<String> {
        let first = from.split("::").next().unwrap_or_default();
        if first != "crate" && self.crates.contains(first) {
            return None;
        }
        // An external crate — `std::sync` — is neither same-crate nor in the
        // workspace, and `scope_of` returns `None` for it too.
        self.scope_of(reference, from)
            .filter(|scope| scope.starts_with(crate_root_of(reference)))
    }

    /// The kind of the item that `<from>::<name>` names, following re-exports.
    ///
    /// `reference` is the file that spells `from`, because `crate::` and a bare
    /// module name are both relative to the crate that file belongs to.
    ///
    /// # Errors
    ///
    /// The sentence to report: a scope in a crate outside the workspace, a name
    /// nothing under the scope declares or re-exports, two kinds for one name, or
    /// a chain longer than [`MAX_HOPS`].
    fn kind(
        &self,
        reference: &str,
        from: &str,
        name: &str,
        hops: usize,
    ) -> core::result::Result<Kind, String> {
        if hops == 0 {
            return Err(format!(
                "the re-export chain reaching `{from}::{name}` is longer than {MAX_HOPS} hops, or \
                 it is a cycle"
            ));
        }
        let scope = self.scope_of(reference, from).ok_or_else(|| {
            format!(
                "`{from}::{name}` is declared in a crate outside this workspace, whose rustdoc \
                 tree this site does not publish"
            )
        })?;

        let mut found: BTreeSet<Kind> = self
            .declared
            .iter()
            .filter(|((path, declared), _)| declared == name && in_scope(path, &scope))
            .flat_map(|(_, kinds)| kinds.iter().copied())
            .collect();

        if found.is_empty() {
            // Not declared here, so it is re-exported from somewhere else —
            // `atune_core::study::Cursor` is `crate::storage::Cursor`.
            let onward: Vec<(&String, &Reexport)> = self
                .reexported
                .iter()
                .filter(|((path, exported), _)| exported == name && in_scope(path, &scope))
                .flat_map(|((path, _), sources)| sources.iter().map(move |source| (path, source)))
                .collect();
            for (path, source) in onward {
                found.insert(self.kind(path, &source.from, &source.source_name, hops - 1)?);
            }
        }

        let mut found = found.into_iter();
        let Some(kind) = found.next() else {
            return Err(format!(
                "no `pub` item named `{name}` is declared or re-exported under `{scope}`, so its \
                 rustdoc page could be `struct.{name}.html`, `trait.{name}.html` or something else"
            ));
        };
        if let Some(other) = found.next() {
            return Err(format!(
                "`{name}` resolves to two kinds under `{scope}` — a {} and a {} — which have \
                 different rustdoc pages",
                kind.disambiguator(),
                other.disambiguator()
            ));
        }
        Ok(kind)
    }

    /// The directory and name of a non-inlined re-export's rustdoc page.
    ///
    /// A same-crate re-export whose source path is public links to the original
    /// declaration. If the source path is private, rustdoc creates a page under
    /// the re-export's spelling, and a later re-export must keep pointing at that
    /// page. An explicitly inlined intermediate in the same module is itself the
    /// target rustdoc exposes to a forwarding re-export; an inline in another
    /// public module remains transparent to that forwarding path.
    fn page_target(
        &self,
        reference: &str,
        from: &str,
        name: &str,
        hops: usize,
    ) -> core::result::Result<(String, String), String> {
        if hops == 0 {
            return Err(format!(
                "the re-export chain reaching `{from}::{name}` is longer than {MAX_HOPS} hops, or \
                 it is a cycle"
            ));
        }
        let scope = self.scope_of(reference, from).ok_or_else(|| {
            format!(
                "`{from}::{name}` is declared in a crate outside this workspace, whose rustdoc \
                 tree this site does not publish"
            )
        })?;
        let declarations: Vec<&(String, String)> = self
            .declared
            .keys()
            .filter(|(path, declared)| declared == name && in_scope(path, &scope))
            .collect();
        if !declarations.is_empty() {
            return Ok((doc_dir_of(&scope), name.to_owned()));
        }

        let onward: Vec<(&String, &Reexport)> = self
            .reexported
            .iter()
            .filter(|((path, exported), _)| exported == name && in_scope(path, &scope))
            .flat_map(|((path, _), sources)| sources.iter().map(move |source| (path, source)))
            .collect();
        if onward.is_empty() {
            return Err(format!(
                "no `pub` item named `{name}` is declared or re-exported under `{scope}`, so its \
                 rustdoc page could be `struct.{name}.html`, `trait.{name}.html` or something else"
            ));
        }

        let mut targets = BTreeSet::new();
        for (path, source) in onward {
            let source_module = module_dir_of(path);
            let source_public = self
                .same_crate_scope(path, &source.from)
                .is_some_and(|scope| self.public_scopes.contains(&scope));
            let same_module_inline =
                source.inline && source_module == module_dir_of(reference) && source_public;
            let target = if !source_public || same_module_inline {
                (doc_dir_of(&source_module), name.to_owned())
            } else {
                self.page_target(path, &source.from, &source.source_name, hops - 1)?
            };
            targets.insert(target);
        }
        let mut targets = targets.into_iter();
        let Some(target) = targets.next() else {
            return Err(format!(
                "no rustdoc page target found for `{name}` under `{scope}`"
            ));
        };
        if targets.next().is_some() {
            return Err(format!(
                "`{name}` resolves to multiple rustdoc page targets under `{scope}`"
            ));
        }
        Ok(target)
    }

    /// Whether the source item carries #[doc(hidden)], following re-exports.
    ///
    /// Hidden declarations remain in the index because an explicitly inlined
    /// public re-export can still produce a rustdoc page for them. This query is
    /// used only for a non-inlined re-export, which rustdoc omits when any source
    /// declaration or intermediate re-export is hidden.
    fn is_hidden(
        &self,
        reference: &str,
        from: &str,
        name: &str,
        hops: usize,
    ) -> core::result::Result<bool, String> {
        if hops == 0 {
            return Err(format!(
                "the re-export chain reaching `{from}::{name}` is longer than {MAX_HOPS} hops, or \
                 it is a cycle"
            ));
        }
        let scope = self.scope_of(reference, from).ok_or_else(|| {
            format!(
                "`{from}::{name}` is declared in a crate outside this workspace, whose rustdoc \
                 tree this site does not publish"
            )
        })?;
        let declarations: Vec<&(String, String)> = self
            .declared
            .keys()
            .filter(|(path, declared)| declared == name && in_scope(path, &scope))
            .collect();
        if !declarations.is_empty() {
            return Ok(declarations.iter().any(|(path, declared)| {
                self.hidden_declarations
                    .contains(&((*path).clone(), (*declared).clone()))
            }));
        }

        let onward: Vec<(&String, &Reexport)> = self
            .reexported
            .iter()
            .filter(|((path, exported), _)| exported == name && in_scope(path, &scope))
            .flat_map(|((path, _), sources)| sources.iter().map(move |source| (path, source)))
            .collect();
        for (path, source) in onward {
            if source.hidden || self.is_hidden(path, &source.from, &source.source_name, hops - 1)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The source directory a re-export path names, relative to the file that
    /// spells it.
    ///
    /// Three forms, and the third is the one that was once wrong. `crate::a::b` is
    /// absolute from the referencing file's crate root. A first segment naming a
    /// workspace crate is that crate's root. Anything else is **relative to the
    /// referencing file's own module directory** — not to its crate root, which is
    /// only the same thing in a crate-root file. So `pub use gp::TvGp;` in
    /// `crates/atune/src/pb2/mod.rs` is `crates/atune/src/pb2/gp`, and reading it as
    /// `crates/atune/src/gp` finds a different module that happens to exist.
    ///
    /// `None` when the path's first segment is a crate outside the workspace —
    /// `std::sync::Arc` — whose pages this site does not publish.
    fn scope_of(&self, reference: &str, from: &str) -> Option<String> {
        let mut segments = from.split("::").peekable();
        let first = *segments.peek().unwrap_or(&"");
        let mut scope = if first == "crate" {
            segments.next();
            crate_root_of(reference).to_owned()
        } else if self.crates.contains(first) {
            segments.next();
            format!("{CRATES_DIR}/{first}/src")
        } else {
            // Relative to whichever module the reference *is* — but only if such a
            // module exists in this workspace. `std::sync::Arc` is spelled exactly
            // like a relative path and is not one, and the difference is decided by
            // *looking*: nothing in the index lies under the scope an external path
            // would name. That is a test rather than a guess about how many
            // segments an external path has, which is what the earlier reading did.
            let candidate = format!("{}/{}", module_dir_of(reference), from.replace("::", "/"));
            return self.has_scope(&candidate).then_some(candidate);
        };
        for segment in segments {
            scope.push('/');
            scope.push_str(segment);
        }
        Some(scope)
    }
}

/// Whether a source file lies inside a module scope.
///
/// A module is either a directory (`…/sampler/mod.rs`) or a file
/// (`…/sampler.rs`), and both spellings are in this workspace.
fn in_scope(path: &str, scope: &str) -> bool {
    path == scope || path.starts_with(&format!("{scope}/")) || path == format!("{scope}.rs")
}

/// The `src` directory of the crate a file belongs to.
fn crate_root_of(path: &str) -> &str {
    path.find("/src/")
        .map_or(path, |at| &path[..at + "/src".len()])
}

fn is_doc_hidden(attrs: &[Attribute]) -> bool {
    has_doc_attribute(attrs, "hidden")
}

fn is_doc_inline(attrs: &[Attribute]) -> bool {
    has_doc_attribute(attrs, "inline")
}

fn has_doc_attribute(attrs: &[Attribute], name: &str) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("doc")
            && attr
                .parse_args_with(
                    syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated,
                )
                .is_ok_and(|metas| metas.iter().any(|meta| meta.path().is_ident(name)))
    })
}

fn is_doc_hidden_item(item: &Item) -> bool {
    let attrs = match item {
        Item::Const(item) => &item.attrs,
        Item::Enum(item) => &item.attrs,
        Item::Fn(item) => &item.attrs,
        Item::Macro(item) => &item.attrs,
        Item::Mod(item) => &item.attrs,
        Item::Static(item) => &item.attrs,
        Item::Struct(item) => &item.attrs,
        Item::Trait(item) => &item.attrs,
        Item::TraitAlias(item) => &item.attrs,
        Item::Type(item) => &item.attrs,
        Item::Union(item) => &item.attrs,
        Item::Use(item) => &item.attrs,
        _ => return false,
    };
    is_doc_hidden(attrs)
}

/// The public names one item declares, with their kinds.
///
/// Usually one; a `#[proc_macro_derive(Space, …)] pub fn derive_space` declares a
/// *derive macro* called `Space`, which is the name the facade re-exports and the
/// name rustdoc files under `derive.Space.html`.
fn item_kinds(item: &Item) -> Vec<(String, Kind)> {
    match item {
        Item::Struct(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::Struct)]
        }
        Item::Enum(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::Enum)]
        }
        Item::Union(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::Union)]
        }
        Item::Trait(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::Trait)]
        }
        Item::TraitAlias(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::TraitAlias)]
        }
        Item::Type(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::Type)]
        }
        Item::Const(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::Const)]
        }
        Item::Static(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::Static)]
        }
        Item::Mod(declaration) if is_public(&declaration.vis) => {
            vec![(declaration.ident.to_string(), Kind::Module)]
        }
        Item::Macro(declaration) => declaration
            .ident
            .as_ref()
            .filter(|_| has_attribute(&declaration.attrs, "macro_export"))
            .map_or_else(Vec::new, |ident| vec![(ident.to_string(), Kind::Macro)]),
        Item::Fn(declaration) => {
            let own = declaration.sig.ident.to_string();
            match proc_macro_kind(&declaration.attrs, &own) {
                Some(macro_item) => vec![macro_item],
                None if is_public(&declaration.vis) => vec![(own, Kind::Fn)],
                None => Vec::new(),
            }
        }
        _ => Vec::new(),
    }
}

/// The macro a `#[proc_macro*]` function declares, and its kind.
///
/// A proc macro is a function in the source and a macro in the documentation, and
/// the two need not share a name: `#[proc_macro_derive(Space, attributes(space))]
/// pub fn derive_space` declares `Space`. Reading the attribute is the only way to
/// learn the exported name.
fn proc_macro_kind(attrs: &[Attribute], own: &str) -> Option<(String, Kind)> {
    for attr in attrs {
        if attr.path().is_ident("proc_macro_derive") {
            // The argument list is `Space, attributes(space)`, and the first entry
            // is the derive's name. Parsed whole so that the trailing
            // `attributes(…)` does not make the parse fail.
            let parsed = attr.parse_args_with(
                syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated,
            );
            let name = parsed
                .ok()
                .and_then(|args| args.into_iter().next())
                .and_then(|first| first.path().get_ident().map(ToString::to_string));
            if let Some(name) = name {
                return Some((name, Kind::Derive));
            }
        }
        // A function-like or attribute proc macro is documented under the
        // function's own name. Named here rather than left to the `Item::Fn` arm,
        // which would file it as `fn.name.html`.
        if attr.path().is_ident("proc_macro") {
            return Some((own.to_owned(), Kind::Macro));
        }
        if attr.path().is_ident("proc_macro_attribute") {
            return Some((own.to_owned(), Kind::Attr));
        }
    }
    None
}

/// Does this item carry `#[<name>]`?
fn has_attribute(attrs: &[Attribute], name: &str) -> bool {
    attrs.iter().any(|attr| attr.path().is_ident(name))
}

/// Public items declared by a `macro_rules!` expansion, which no parse of the
/// source can see as items: the `struct` is in the expansion, not in the file.
///
/// `crates/atune_core/src/id.rs` is the case — `StudyId`, `TrialId`, `TrialNumber`
/// and `WorkerId` are four `define_id!` invocations, all four are re-exported as
/// `atune::id::*`, and rustdoc files them under `struct.StudyId.html`. Read as a
/// registry rather than recorded as a list:
///
/// 1. a `macro_rules!` *definition* whose expansion carries exactly one
///    `pub <keyword>` declaration at its own top level declares items of that kind
///    — a `pub const fn` inside an `impl` block is nested, and is not counted;
/// 2. an *invocation* of such a macro declares the one bare identifier it carries
///    at the top level, doc comments (which tokenise as `#[doc = …]` groups)
///    excluded.
///
/// Anything else contributes nothing, so the name stays unresolved and the caller
/// reports it. A macro this reading misjudges cannot pass silently either: the kind
/// it yields would sit beside the declaration the parse *can* see, and two kinds
/// for one name is an error.
fn macro_declared(items: &[&Item]) -> Vec<(String, Kind)> {
    let mut declaring: BTreeMap<String, Kind> = BTreeMap::new();
    for item in items {
        let Item::Macro(macro_item) = item else {
            continue;
        };
        let Some(ident) = &macro_item.ident else {
            continue;
        };
        if let Some(kind) = expansion_kind(macro_item.mac.tokens.clone()) {
            declaring.insert(ident.to_string(), kind);
        }
    }

    let mut declared = Vec::new();
    for item in items {
        let Item::Macro(macro_item) = item else {
            continue;
        };
        if macro_item.ident.is_some() {
            continue;
        }
        let Some(kind) = macro_item
            .mac
            .path
            .get_ident()
            .and_then(|name| declaring.get(&name.to_string()))
        else {
            continue;
        };
        let idents: Vec<String> = macro_item
            .mac
            .tokens
            .clone()
            .into_iter()
            .filter_map(|token| match token {
                proc_macro2::TokenTree::Ident(ident) => Some(ident.to_string()),
                _ => None,
            })
            .collect();
        if let [only] = idents.as_slice() {
            declared.push((only.clone(), *kind));
        }
    }
    declared
}

/// The one kind a `macro_rules!` expansion declares at its top level, if exactly
/// one.
fn expansion_kind(tokens: proc_macro2::TokenStream) -> Option<Kind> {
    let mut found: BTreeSet<Kind> = BTreeSet::new();
    // A `macro_rules!` definition's tokens are `(pattern) => { expansion };` per
    // rule, so the expansion is the group that follows each `=>`.
    let mut expect_expansion = false;
    for token in tokens {
        match token {
            proc_macro2::TokenTree::Punct(punct) if punct.as_char() == '>' => {
                expect_expansion = true;
            }
            proc_macro2::TokenTree::Group(group) if expect_expansion => {
                expect_expansion = false;
                found.extend(top_level_public_kinds(group.stream()));
            }
            _ => {}
        }
    }
    let mut found = found.into_iter();
    match (found.next(), found.next()) {
        (Some(only), None) => Some(only),
        _ => None,
    }
}

/// The kinds of the `pub <keyword>` declarations at the top level of a token
/// stream.
fn top_level_public_kinds(tokens: proc_macro2::TokenStream) -> BTreeSet<Kind> {
    let flat: Vec<proc_macro2::TokenTree> = tokens.into_iter().collect();
    let mut kinds = BTreeSet::new();
    for window in flat.windows(3) {
        let [first, second, third] = window else {
            continue;
        };
        let (proc_macro2::TokenTree::Ident(first), proc_macro2::TokenTree::Ident(second)) =
            (first, second)
        else {
            continue;
        };
        if first != "pub" {
            continue;
        }
        let third_is_fn = matches!(third, proc_macro2::TokenTree::Ident(ident) if ident == "fn");
        let kind = match second.to_string().as_str() {
            "struct" => Kind::Struct,
            "enum" => Kind::Enum,
            "union" => Kind::Union,
            "trait" => Kind::Trait,
            "type" => Kind::Type,
            "mod" => Kind::Module,
            "fn" => Kind::Fn,
            // `pub const fn` is a function; only a bare `pub const NAME` is a
            // constant, and the same for `pub static`.
            "const" if !third_is_fn => Kind::Const,
            "static" if !third_is_fn => Kind::Static,
            _ => continue,
        };
        kinds.insert(kind);
    }
    kinds
}

// ---------------------------------------------------------------------------
// The Python half
// ---------------------------------------------------------------------------

/// Every Python symbol, as its dotted path → `page.md#anchor`.
///
/// The top-level module's members carry a `mkdocstrings` anchor each — one per
/// class, function and member, minted from the live object's canonical path — and
/// `mkdocs build --strict` validates every one of them. The `#[pymodule]`
/// submodules have no `:::` block to mint anchors from, so their symbols
/// point at the section that documents them.
///
/// A submodule is reached **twice**: once as a member of the top-level surface and
/// once as a surface of its own, and it is the first of those that produced this
/// generator's one fail-open bug — `atune.samplers` was written with a
/// `mkdocstrings` anchor because the *enclosing* surface has no section, even
/// though the symbol itself is a submodule. The section is therefore looked up by
/// the symbol's own dotted path first, and [`check_submodules_use_their_section`]
/// re-checks the whole map afterwards so the same slip cannot come back through a
/// different route.
///
/// An **alias** is the second such trap and produced the same class of dead link.
/// `atune.TrialPruned` and `atune.Pruned` are one live class object bound under two
/// names, so `mkdocstrings` renders it once and mints one anchor, from the
/// canonical path; a per-name anchor for the second spelling never exists. The map
/// therefore points an alias at **its target's** anchor — the section of the page
/// that does document the object — and [`resolve_aliases`] fails closed if the
/// target resolved to nothing, because a silently dropped alias is the dead link
/// this pass exists to remove.
fn python_symbols() -> Result<BTreeMap<String, String>> {
    let surfaces = super::pystub::introspect()?;
    let sections: BTreeMap<&str, &str> = SUBMODULE_SECTIONS.iter().copied().collect();

    let mut symbols = BTreeMap::new();
    let mut aliases: Vec<(String, String)> = Vec::new();
    for surface in &surfaces {
        let section = sections.get(surface.dotted).copied();
        for member in &surface.members {
            let dotted = format!("{}.{}", surface.dotted, member.name);
            // The symbol's own path decides, and the enclosing surface's is only
            // the fallback: `atune.samplers` is a submodule whether it is met as
            // `atune`'s member or as a surface in its own right.
            let anchor = sections.get(dotted.as_str()).copied().or(section);
            let target = match anchor {
                Some(anchor) => format!("{PYTHON_PAGE}#{anchor}"),
                None => format!("{PYTHON_PAGE}#{dotted}"),
            };
            symbols.insert(dotted.clone(), target.clone());
            // Compiled submodule classes have public methods too. Preserve
            // every dotted lookup even though they share the section anchor.
            // Top-level class members each have an anchor of their own.
            if anchor.is_some() {
                if let super::pystub::MemberKind::Class { members, .. } = &member.kind {
                    for nested in members {
                        symbols.insert(format!("{dotted}.{}", nested.name), target.clone());
                    }
                }
                continue;
            }
            match &member.kind {
                super::pystub::MemberKind::Class { members, .. } => {
                    for nested in members {
                        let nested_path = format!("{dotted}.{}", nested.name);
                        symbols.insert(nested_path.clone(), format!("{PYTHON_PAGE}#{nested_path}"));
                    }
                }
                // Recorded, not resolved here: the target may live on a surface
                // this loop has not reached yet.
                super::pystub::MemberKind::Alias { target } => {
                    aliases.push((dotted, target.clone()));
                }
                _ => {}
            }
        }
    }
    resolve_aliases(&mut symbols, &aliases)?;

    for (dotted, anchor) in SUBMODULE_SECTIONS {
        if !symbols.values().any(|target| target.ends_with(anchor)) {
            return Err(unclassifiable(format!(
                "no live symbol resolved to `{PYTHON_PAGE}#{anchor}`, so either `{dotted}` has \
                 lost its members or this generator's submodule table names a module that no \
                 longer exists"
            )));
        }
    }
    check_submodules_use_their_section(&symbols)?;
    Ok(symbols)
}

/// Repoints every alias at the anchor its canonical target resolved to.
///
/// `pystub`'s [`canonicalize_aliases`](super::pystub) has already decided which of
/// several names for one live class is canonical; this only follows that decision
/// into the map. The target is looked up in the finished map rather than
/// re-derived, so an alias to a *submodule* symbol lands on the submodule's
/// section exactly as the symbol itself does, with no second rule to keep in step.
///
/// # Errors
///
/// [`Error::Unclassifiable`](crate::error::Error) when the target has no entry.
/// That cannot happen while both names come from the same introspection pass, and
/// it is an error rather than a skip precisely because the alternative — leaving
/// the alias pointing at an anchor minted from its own name — is the dead link
/// `check-api-links` found in the map (`atune.TrialPruned`).
fn resolve_aliases(
    symbols: &mut BTreeMap<String, String>,
    aliases: &[(String, String)],
) -> Result<()> {
    for (dotted, target) in aliases {
        let Some(resolved) = symbols.get(target).cloned() else {
            return Err(unclassifiable(format!(
                "`{dotted}` is a second name for `{target}`, which resolved to no page: \
                 `mkdocstrings` mints one anchor per live object, from the canonical path, so \
                 the alias has nowhere of its own to point and the target must be in the map"
            )));
        };
        symbols.insert(dotted.clone(), resolved);
    }
    Ok(())
}

/// Fails if a submodule symbol was given a `mkdocstrings` anchor.
///
/// The invariant, stated once so that no future edit to the loop above has to
/// restate it: **a symbol that is a `#[pymodule]` submodule, or lives under one,
/// resolves to that submodule's section anchor and to nothing else.** A
/// `mkdocstrings` anchor is minted from a `:::` directive, `docs/api/python.md`
/// carries none for these submodules, and `mkdocs build --strict` only notices
/// when a page happens to name the symbol — so the check has to be here, where it
/// runs on every symbol on every build.
fn check_submodules_use_their_section(symbols: &BTreeMap<String, String>) -> Result<()> {
    for (dotted, target) in symbols {
        let Some((_, anchor)) = SUBMODULE_SECTIONS
            .iter()
            .find(|(module, _)| dotted == module || dotted.starts_with(&format!("{module}.")))
        else {
            continue;
        };
        let expected = format!("{PYTHON_PAGE}#{anchor}");
        if target != &expected {
            return Err(unclassifiable(format!(
                "`{dotted}` is a `#[pymodule]` submodule symbol and resolves to `{target}`, but a \
                 submodule has no `:::` directive on {PYTHON_PAGE} and therefore no anchor of its \
                 own; it must resolve to `{expected}`, the section that documents it"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The CLI half
// ---------------------------------------------------------------------------

/// Every documented command, as its spelling → `page.md#anchor`.
///
/// The anchor is the slug Python-Markdown's `toc` extension mints for the `cli`
/// generator's own ``## `atune run` `` heading: a backtick is not a word
/// character, so the slug is the command with its spaces hyphenated.
fn cli_symbols() -> Result<BTreeMap<String, String>> {
    let mut command = atune_cli::Cli::command();
    // Populates the synthesised subcommands and display names; without it the
    // getters describe a half-built command.
    command.build();
    let mut symbols = BTreeMap::new();
    collect_commands(&command, "", &mut symbols)?;
    Ok(symbols)
}

/// Records one command and recurses into its subcommands.
fn collect_commands(
    command: &Command,
    ancestry: &str,
    into: &mut BTreeMap<String, String>,
) -> Result<()> {
    let name = command.get_name();
    let full_name = if ancestry.is_empty() {
        name.to_owned()
    } else {
        format!("{ancestry} {name}")
    };
    if !full_name
        .chars()
        .all(|character| character.is_ascii_lowercase() || character == '-' || character == ' ')
    {
        return Err(unclassifiable(format!(
            "the command `{full_name}` carries a character this generator cannot slug; the anchor \
             on {CLI_PAGE} is the heading's `toc` slug, and only `[a-z-]` and spaces round-trip \
             through it unchanged"
        )));
    }
    into.insert(
        full_name.clone(),
        format!("{CLI_PAGE}#{}", full_name.replace(' ', "-")),
    );
    for sub in command.get_subcommands() {
        if sub.is_hide_set() || sub.get_name() == SYNTHETIC_SUBCOMMAND {
            continue;
        }
        collect_commands(sub, &full_name, into)?;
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
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests may panic"
)]
mod tests {
    use super::{
        ApiLinks, CORE, DERIVE, FACADE, Kind, MAX_HOPS, Sources, Walk, cli_symbols, crate_root_of,
        disambiguate, module_dir_of, python_symbols, rust_symbols, site_base, workspace_crates,
    };
    use crate::generated_doc::{Framing, GeneratedDoc};
    use crate::rust_source::{self, SourceFile};
    use std::collections::{BTreeMap, BTreeSet};

    /// The Rust half, resolved against the real tree.
    fn rust() -> BTreeMap<String, String> {
        rust_symbols(&workspace_crates().unwrap()).unwrap()
    }

    /// The three indexed crates, as the generator itself indexes them.
    fn sources() -> Sources {
        let groups: Vec<Vec<SourceFile>> = [FACADE, CORE, DERIVE]
            .into_iter()
            .map(|directory| rust_source::walk(super::GENERATOR, directory).unwrap())
            .collect();
        let borrowed: Vec<&Vec<SourceFile>> = groups.iter().collect();
        Sources::index(&borrowed, workspace_crates().unwrap().into_keys().collect())
    }

    fn synthetic_rust(root: &str, extra_files: &[(&str, &str)]) -> BTreeMap<String, String> {
        let mut files = vec![SourceFile {
            path: "crates/fake/src/lib.rs".to_owned(),
            file: syn::parse_file(root).unwrap(),
        }];
        files.extend(extra_files.iter().map(|(path, source)| SourceFile {
            path: (*path).to_owned(),
            file: syn::parse_file(source).unwrap(),
        }));

        let groups = [files];
        let borrowed: Vec<&Vec<SourceFile>> = groups.iter().collect();
        let sources = Sources::index(&borrowed, ["fake".to_owned()].into_iter().collect());
        let files = groups[0]
            .iter()
            .map(|file| (file.path.as_str(), file))
            .collect();
        let mut walk = Walk {
            sources: &sources,
            files,
            collected: BTreeMap::new(),
            unresolved: Vec::new(),
            queue: Vec::new(),
            walked: BTreeSet::new(),
        };

        let root = &groups[0][0];
        walk.module("crates/fake/src/lib.rs", "fake", "fake", &root.file.items);
        while let Some(pending) = walk.queue.pop() {
            walk.pending(&pending);
        }
        assert!(walk.unresolved.is_empty(), "{:#?}", walk.unresolved);
        disambiguate(walk.collected)
    }

    #[test]
    fn hidden_declarations_and_reexports_follow_the_documented_boundary() {
        let rust = synthetic_rust(
            r"
                #[doc(hidden)]
                pub struct Hidden;

                pub struct Visible;

                #[doc(hidden)]
                pub use crate::Visible as HiddenReexport;

                #[doc(hidden, inline)]
                pub use crate::Visible as CombinedHiddenInline;

                pub use crate::Hidden as HiddenNoInline;

                #[doc(inline)]
                pub use crate::Hidden as HiddenInline;

                #[doc(inline)]
                pub use crate::Hidden as InlineIntermediate;

                pub use crate::InlineIntermediate as ForwardThroughInline;

                pub use crate::HiddenReexport as ForwardNoInline;

                #[doc(inline)]
                pub use crate::HiddenReexport as ForwardInline;

            ",
            &[],
        );

        for hidden in [
            "fake::Hidden",
            "fake::HiddenReexport",
            "fake::CombinedHiddenInline",
            "fake::HiddenNoInline",
            "fake::ForwardThroughInline",
            "fake::ForwardNoInline",
        ] {
            assert!(!rust.contains_key(hidden), "{hidden}");
        }
        for visible in [
            ("fake::Visible", "fake/struct.Visible.html"),
            ("fake::HiddenInline", "fake/struct.HiddenInline.html"),
            ("fake::ForwardInline", "fake/struct.ForwardInline.html"),
        ] {
            assert_eq!(
                rust.get(visible.0).map(String::as_str),
                Some(visible.1),
                "{}",
                visible.0
            );
        }
    }

    #[test]
    fn an_inline_intermediate_reexport_keeps_the_canonical_forward_target() {
        let rust = synthetic_rust(
            r"
                pub mod source;

                #[doc(inline)]
                pub use crate::source::Visible as Intermediate;

                pub use crate::Intermediate as Forward;
            ",
            &[("crates/fake/src/source.rs", "pub struct Visible;")],
        );

        assert_eq!(
            rust.get("fake::Intermediate").map(String::as_str),
            Some("fake/struct.Intermediate.html")
        );
        assert_eq!(
            rust.get("fake::Forward").map(String::as_str),
            Some("fake/struct.Intermediate.html")
        );
    }

    #[test]
    fn an_inline_alias_in_a_public_module_remains_transparent_to_root_reexports() {
        let rust = synthetic_rust(
            r"
                pub mod source;

                pub use crate::source::Intermediate as Intermediate;
                pub use crate::Intermediate as Forward;
            ",
            &[(
                "crates/fake/src/source.rs",
                r"
                    pub struct Visible;

                    #[doc(inline)]
                    pub use crate::source::Visible as Intermediate;
                ",
            )],
        );

        for symbol in ["fake::Intermediate", "fake::Forward"] {
            assert_eq!(
                rust.get(symbol).map(String::as_str),
                Some("fake/source/struct.Visible.html"),
                "{symbol}"
            );
        }
        assert_eq!(
            rust.get("fake::source::Intermediate").map(String::as_str),
            Some("fake/source/struct.Intermediate.html")
        );
    }

    #[test]
    fn hidden_modules_stay_hidden_but_their_public_reexports_survive() {
        let rust = synthetic_rust(
            r"
                #[doc(hidden)]
                pub mod hidden;

                pub mod public;

                pub mod visible {
                    pub struct Item;
                }

                pub use crate::hidden::Nested as NestedAlias;
                pub use crate::hidden as HiddenModuleNoInline;

                #[doc(inline)]
                pub use crate::hidden as HiddenModuleInline;

                #[doc(inline)]
                pub use crate::public::Secret as PublicModuleInline;
            ",
            &[
                ("crates/fake/src/hidden.rs", "pub struct Nested;"),
                (
                    "crates/fake/src/public.rs",
                    "#[doc(hidden)] pub struct Secret;",
                ),
            ],
        );

        for hidden in ["fake::hidden", "fake::HiddenModuleNoInline"] {
            assert!(!rust.contains_key(hidden), "{hidden}");
        }
        for visible in [
            ("fake::visible", "fake/visible/index.html"),
            ("fake::visible::Item", "fake/visible/struct.Item.html"),
            ("fake::NestedAlias", "fake/struct.NestedAlias.html"),
            (
                "fake::HiddenModuleInline",
                "fake/HiddenModuleInline/index.html",
            ),
            (
                "fake::HiddenModuleInline::Nested",
                "fake/HiddenModuleInline/struct.Nested.html",
            ),
            (
                "fake::PublicModuleInline",
                "fake/struct.PublicModuleInline.html",
            ),
        ] {
            assert_eq!(
                rust.get(visible.0).map(String::as_str),
                Some(visible.1),
                "{}",
                visible.0
            );
        }
    }

    #[test]
    fn a_hidden_chain_cycle_is_reported_instead_of_treated_as_hidden() {
        let files = vec![SourceFile {
            path: "crates/fake/src/lib.rs".to_owned(),
            file: syn::parse_file(
                r"
                    pub use crate::LoopB as LoopA;
                    pub use crate::LoopA as LoopB;
                ",
            )
            .unwrap(),
        }];
        let groups = [files];
        let borrowed: Vec<&Vec<SourceFile>> = groups.iter().collect();
        let sources = Sources::index(&borrowed, ["fake".to_owned()].into_iter().collect());
        let error = sources
            .is_hidden("crates/fake/src/lib.rs", "crate", "LoopA", MAX_HOPS)
            .expect_err("the cycle must remain an unresolved chain");
        assert!(error.contains("longer than"), "{error}");
    }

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
    fn a_cross_crate_re_export_is_inlined_where_it_is_re_exported() {
        let rust = rust();
        // Every expectation here was checked against
        // `cargo doc --workspace --all-features --no-deps`.
        for (symbol, page) in [
            ("atune::sampler::Random", "atune/sampler/struct.Random.html"),
            ("atune::Error", "atune/enum.Error.html"),
            (
                "atune::sampler::SamplerState",
                "atune/sampler/type.SamplerState.html",
            ),
            (
                "atune::scheduler::bracket_of",
                "atune/scheduler/fn.bracket_of.html",
            ),
            (
                "atune::scheduler::DEFAULT_ALPHA",
                "atune/scheduler/constant.DEFAULT_ALPHA.html",
            ),
            ("atune::space::dsl", "atune/space/dsl/index.html"),
            (
                "atune::storage::conformance",
                "atune/storage/conformance/index.html",
            ),
            (
                "atune::sampler::Sampler",
                "atune/sampler/trait.Sampler.html",
            ),
        ] {
            assert_eq!(rust.get(symbol).map(String::as_str), Some(page), "{symbol}");
        }
    }

    #[test]
    fn a_same_crate_re_export_keeps_its_declaration_page() {
        let rust = rust();
        // `pub use crate::gp::GpEi;` inside `pub mod sampler`: rustdoc links
        // rather than inlines, so `atune/sampler/struct.GpEi.html` does not exist.
        for (symbol, page) in [
            ("atune::sampler::GpEi", "atune/gp/struct.GpEi.html"),
            ("atune::sampler::HyperFit", "atune/gp/enum.HyperFit.html"),
            (
                "atune::storage::SqliteStorage",
                "atune/sqlite/struct.SqliteStorage.html",
            ),
            ("atune::scheduler::Pb2", "atune/pb2/struct.Pb2.html"),
            // ... while a re-export out of a *private* module is inlined instead.
            ("atune::open_storage", "atune/fn.open_storage.html"),
            (
                "atune::param_importances",
                "atune/importance/fn.param_importances.html",
            ),
        ] {
            assert_eq!(rust.get(symbol).map(String::as_str), Some(page), "{symbol}");
        }
    }

    #[test]
    fn a_re_export_of_a_re_export_is_followed_to_its_declaration() {
        // `atune::study::Cursor` is the facade re-exporting
        // `atune_core::study::Cursor`, which is itself `crate::storage::Cursor`.
        // One hop short and the kind is unknown.
        let rust = rust();
        assert_eq!(
            rust.get("atune::study::Cursor").map(String::as_str),
            Some("atune/study/struct.Cursor.html")
        );
        assert_eq!(
            rust.get("atune::storage::Cursor").map(String::as_str),
            Some("atune/storage/struct.Cursor.html")
        );
    }

    #[test]
    fn a_macro_declared_type_is_resolved_from_the_macro_that_declares_it() {
        // The four id newtypes are `define_id!` expansions, so no `Item::Struct`
        // for them exists in `crates/atune_core/src/id.rs`.
        let rust = rust();
        for name in ["StudyId", "TrialId", "TrialNumber", "WorkerId"] {
            assert_eq!(
                rust.get(&format!("atune::id::{name}")).map(String::as_str),
                Some(format!("atune/id/struct.{name}.html").as_str()),
                "{name}"
            );
        }
    }

    #[test]
    fn one_name_that_is_two_items_gets_two_disambiguated_keys() {
        let rust = rust();
        // `atune::Space` is the trait and the derive macro, and rustdoc writes
        // both pages, so neither may claim the bare spelling.
        assert!(!rust.contains_key("atune::Space"));
        assert_eq!(
            rust.get("trait@atune::Space").map(String::as_str),
            Some("atune/trait.Space.html")
        );
        assert_eq!(
            rust.get("derive@atune::Space").map(String::as_str),
            Some("atune/derive.Space.html")
        );
    }

    #[test]
    fn a_re_exported_crate_points_at_its_own_tree() {
        assert_eq!(
            rust().get("atune::atune_core").map(String::as_str),
            Some("atune_core/index.html")
        );
    }

    #[test]
    fn the_prelude_is_a_module_entry_without_members() {
        let rust = rust();
        assert_eq!(
            rust.get("atune::prelude").map(String::as_str),
            Some("atune/prelude/index.html")
        );
        assert!(!rust.contains_key("atune::prelude::Study"));
        // `Arc` is `std`'s, and nothing in the workspace declares it.
        assert!(!rust.contains_key("atune::prelude::Arc"));
    }

    #[test]
    fn every_feature_gated_module_is_in_the_map() {
        let rust = rust();
        for module in [
            "gp",
            "cmaes",
            "pb2",
            "carbs",
            "sqlite",
            "remote",
            "importance",
        ] {
            assert_eq!(
                rust.get(&format!("atune::{module}")).map(String::as_str),
                Some(format!("atune/{module}/index.html").as_str()),
                "{module}"
            );
        }
    }

    #[test]
    fn every_command_of_the_real_cli_is_in_the_map() {
        let cli = cli_symbols().unwrap();
        assert_eq!(
            cli.get("atune run").map(String::as_str),
            Some("reference/cli.md#atune-run")
        );
        // Thirteen subcommands plus the root (since grown by `doctor` and
        // `recipe`), and no synthesised `help`.
        assert_eq!(cli.len(), 14, "{:?}", cli.keys().collect::<Vec<_>>());
        assert!(!cli.contains_key("atune help"));
    }

    #[test]
    fn a_relative_path_resolves_against_the_module_that_spells_it() {
        // The latent bug: `pub use gp::TvGp;` inside `pub mod pb2` means
        // `crate::pb2::gp`, and the earlier reading resolved it against the crate
        // root, where a *different* `gp` module happens to exist. Unreachable while
        // the walk stopped at the crate root; reachable the moment it did not.
        assert_eq!(
            module_dir_of("crates/atune/src/pb2/mod.rs"),
            "crates/atune/src/pb2"
        );
        assert_eq!(module_dir_of("crates/atune/src/lib.rs"), "crates/atune/src");
        assert_eq!(
            module_dir_of("crates/atune/src/transfer.rs"),
            "crates/atune/src/transfer"
        );

        let sources = sources();
        assert_eq!(
            sources.scope_of("crates/atune/src/pb2/mod.rs", "gp"),
            Some("crates/atune/src/pb2/gp".to_owned())
        );
        assert_eq!(
            sources.scope_of("crates/atune/src/lib.rs", "crate::gp"),
            Some("crates/atune/src/gp".to_owned())
        );
        assert_eq!(
            sources.scope_of("crates/atune/src/lib.rs", "atune_core::sampler"),
            Some("crates/atune_core/src/sampler".to_owned())
        );
        // An external crate is spelled exactly like a relative path; what tells
        // them apart is that nothing indexed lies under the scope it would name.
        assert_eq!(
            sources.scope_of("crates/atune/src/lib.rs", "std::sync"),
            None
        );
    }

    #[test]
    fn a_module_is_public_only_when_every_module_above_it_is() {
        let sources = sources();
        for public in [
            "crates/atune/src",
            "crates/atune/src/gp",
            "crates/atune/src/pb2",
            "crates/atune/src/pb2/gp",
            "crates/atune_core/src/storage",
        ] {
            assert!(sources.public_scopes.contains(public), "{public}");
        }
        // Each of these is `mod x;`, not `pub mod x;`, and rustdoc agrees: it
        // writes no `index.html` for any of them (see `check_api_links`).
        for private in [
            "crates/atune/src/gp/kernel",
            "crates/atune/src/gp/logei",
            "crates/atune/src/gp/mle",
            "crates/atune/src/open_storage",
            "crates/atune/src/carbs/acquisition",
        ] {
            assert!(!sources.public_scopes.contains(private), "{private}");
        }
    }

    #[test]
    fn a_crate_root_is_cut_at_its_src_directory() {
        assert_eq!(
            crate_root_of("crates/atune_core/src/study/mod.rs"),
            "crates/atune_core/src"
        );
        assert_eq!(crate_root_of("crates/atune/src/lib.rs"), "crates/atune/src");
    }

    #[test]
    fn a_submodule_resolves_to_its_section_by_either_route() {
        // The fail-open bug: a submodule is met twice — as a member of the top-level
        // surface and as a surface of its own — and the first route wrote a
        // `mkdocstrings` anchor that `docs/api/python.md` mints for nothing.
        let python = python_symbols().unwrap();
        for (dotted, anchor) in super::SUBMODULE_SECTIONS {
            assert_eq!(
                python.get(dotted).map(String::as_str),
                Some(format!("api/python.md#{anchor}").as_str()),
                "{dotted} met as a member of `atune`"
            );
        }
        assert_eq!(
            python.get("atune.samplers.Tpe").map(String::as_str),
            Some("api/python.md#atunesamplers")
        );
        for symbol in [
            "atune.pb2.InRunPopulation.__init__",
            "atune.pb2.InRunPopulation.lineage",
            "atune.pb2.InRunPopulation.snapshot",
            "atune.pb2.Ipbt.round",
            "atune.pb2.Ipbt.decide",
            "atune.pb2.Ipbt.restore",
        ] {
            assert_eq!(
                python.get(symbol).map(String::as_str),
                Some("api/python.md#atunepb2"),
                "{symbol}"
            );
        }
    }

    #[test]
    fn a_submodule_symbol_with_a_mkdocstrings_anchor_is_rejected() {
        // The invariant, checked rather than merely restored: the anchor that
        // caused the fail-open bug must fail the whole generator, not just be absent.
        let symbols = [(
            "atune.samplers.Tpe".to_owned(),
            "api/python.md#atune.samplers.Tpe".to_owned(),
        )]
        .into_iter()
        .collect();
        let error = super::check_submodules_use_their_section(&symbols)
            .expect_err("a mkdocstrings anchor on a submodule symbol must be rejected");
        let message = error.to_string();
        assert!(message.contains("atunesamplers"), "{message}");
        assert!(message.contains("no `:::` directive"), "{message}");
    }

    #[test]
    fn an_alias_points_at_the_anchor_its_target_got() {
        // `atune.TrialPruned` and `atune.Pruned` are one live class under two
        // names. `mkdocstrings` renders it once, so only the canonical name has an
        // `id=` — and the map claimed `#atune.TrialPruned` until `check-api-links`
        // measured the built page and found nothing there.
        let python = python_symbols().unwrap();
        let canonical = python
            .get("atune.Pruned")
            .expect("the canonical name is in the map");
        assert_eq!(python.get("atune.TrialPruned"), Some(canonical));
        assert_eq!(canonical, "api/python.md#atune.Pruned");
    }

    #[test]
    fn an_alias_to_an_unmapped_target_fails_the_generator() {
        // Fail-closed: the alternative is the alias keeping an anchor minted from
        // its own name, which is exactly the dead link this pass removes.
        let mut symbols = BTreeMap::new();
        let error = super::resolve_aliases(
            &mut symbols,
            &[("atune.TrialPruned".to_owned(), "atune.Pruned".to_owned())],
        )
        .expect_err("an alias whose target resolved to nothing must fail");
        let message = error.to_string();
        assert!(message.contains("atune.TrialPruned"), "{message}");
        assert!(message.contains("second name for"), "{message}");
    }

    #[test]
    fn a_key_with_one_item_keeps_its_bare_spelling() {
        let mut collected: BTreeMap<String, BTreeSet<(Kind, String)>> = BTreeMap::new();
        collected.insert(
            "atune::Study".to_owned(),
            [(Kind::Struct, "atune/struct.Study.html".to_owned())]
                .into_iter()
                .collect(),
        );
        assert_eq!(
            disambiguate(collected)
                .get("atune::Study")
                .map(String::as_str),
            Some("atune/struct.Study.html")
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
