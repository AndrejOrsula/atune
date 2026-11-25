//! The Rust half: the facade's re-export lists, each name followed to its
//! declaration for the rustdoc page it lives on.

use crate::error::Result;
use crate::rust_source::{self, SourceFile};
use core::result;
use proc_macro2::TokenTree;
use std::collections::{BTreeMap, BTreeSet};
use syn::punctuated::Punctuated;
use syn::{Attribute, Item, ItemMod, ItemUse, Meta, UseTree, Visibility};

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

/// How many re-exports of a re-export this generator will follow.
///
/// `atune::study::Cursor` is two hops — the facade re-exports
/// `atune_core::study::Cursor`, which re-exports `crate::storage::Cursor`. The
/// bound exists so a cyclic `pub use` is an error rather than a hang.
const MAX_HOPS: usize = 8;

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "api-links";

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
pub(super) struct Sources {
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
    /// Visible `#[macro_export]` declarations, keyed by their defining source file.
    exported_macros: BTreeSet<(String, String)>,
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
struct Walk<'source> {
    /// Every indexed declaration and re-export, plus the public-scope set.
    sources: &'source Sources,
    /// Every parsed file, by repository-relative path, for walking a module body.
    files: BTreeMap<&'source str, &'source SourceFile>,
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
pub(super) fn rust_symbols(crates: &BTreeMap<String, bool>) -> Result<BTreeMap<String, String>> {
    let facade = rust_source::walk(GENERATOR, FACADE)?;
    let core = rust_source::walk(GENERATOR, CORE)?;
    let derive = rust_source::walk(GENERATOR, DERIVE)?;
    let groups: [&[SourceFile]; 3] = [&facade, &core, &derive];
    let lib = facade
        .iter()
        .find(|file| file.path == FACADE_LIB)
        .ok_or_else(|| {
            super::unclassifiable(format!(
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
    // This keeps `atune_gui`'s root as linkable as the facade's — and until these
    // existed, `docs/api/rust.md` had to spell four `https://docs.rs/<crate>` URLs
    // by hand, which would break the rule on the one page about the Rust reference.
    for name in super::registry::crates_with_own_tree(crates)? {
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
    walk.exported_macros();

    if !walk.unresolved.is_empty() {
        return Err(super::unclassifiable(format!(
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
    /// `#[macro_export] macro_rules! storage_conformance_tests` is defined in
    /// the private `atune_core::storage::conformance::macros` module; its only
    /// valid path is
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
    fn submodule(&mut self, reference: &str, key: &str, doc_dir: &str, module: &ItemMod) {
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
            child_dir,
        );
        // The directory the page lives in, without the `/index.html` the map holds.
        let child_dir = join(doc_dir, &name);
        if let Some((_, inner)) = &module.content {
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
        if self.skip_hidden_leaf(reference, &key, leaf) {
            return;
        }
        self.record_leaf(reference, &key, doc_dir, leaf);
    }

    fn skip_hidden_leaf(&mut self, reference: &str, key: &str, leaf: &Leaf) -> bool {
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
                Ok(true) => return true,
                Err(detail) => {
                    self.unresolved.push(format!("`{key}` — {detail}"));
                    return true;
                }
                Ok(false) => {}
            }
        }
        false
    }

    fn record_leaf(&mut self, reference: &str, key: &str, doc_dir: &str, leaf: &Leaf) {
        match self.resolve(reference, doc_dir, leaf) {
            Ok((directory, kind, page_name)) => {
                insert(
                    &mut self.collected,
                    key.to_owned(),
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
                        key.to_owned(),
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

    /// Records `#[macro_export]` declarations from every indexed source file.
    ///
    /// Rust exports these macros from the crate root even when they are defined
    /// under a private module. Walking only public modules would miss that root
    /// export after a definition moves into a private leaf such as
    /// `storage/conformance/macros.rs`. `Sources` indexes only `Kind::Macro` for
    /// `#[macro_export]` items, so this does not expose ordinary private items.
    fn exported_macros(&mut self) {
        let exported: Vec<(String, String)> =
            self.sources.exported_macros.iter().cloned().collect();
        for (reference, name) in exported {
            self.declaration(&reference, "", "", &name, Kind::Macro);
        }
    }

    /// Where a re-exported leaf's rustdoc page lives, what kind of item it is,
    /// and which name rustdoc gave the page.
    ///
    /// # Errors
    ///
    /// The sentence to report when the leaf's declaration cannot be followed, or
    /// when two declarations of the name under one scope disagree about its kind. A
    /// kind decides the file name, so a guess would be a dead link. Returned as a
    /// detail rather than as an [`Error`](crate::error::Error) so the caller can collect every one.
    fn resolve(
        &self,
        reference: &str,
        here: &str,
        leaf: &Leaf,
    ) -> result::Result<(String, Kind, String), String> {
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
fn public_scopes(groups: &[&[SourceFile]]) -> BTreeSet<String> {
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
/// [`check_crates_cover_rust`](super::registry::check_crates_cover_rust) reads to apply the Rust-link policy.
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
/// [`check_crates_cover_rust`](super::registry::check_crates_cover_rust) unable to classify it.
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
        if let Some((_, page)) = items.first().filter(|_| items.len() == 1) {
            resolved.insert(key, page.clone());
            continue;
        }
        for (kind, page) in &items {
            resolved.insert(format!("{}@{key}", kind.disambiguator()), page.clone());
        }
    }
    resolved
}

/// Is this visibility a bare `pub`?
fn is_public(vis: &Visibility) -> bool {
    matches!(vis, Visibility::Public(_))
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
    fn index(groups: &[&[SourceFile]], crates: BTreeSet<String>) -> Self {
        let mut declared: BTreeMap<(String, String), BTreeSet<Kind>> = BTreeMap::new();
        let mut hidden_declarations: BTreeSet<(String, String)> = BTreeSet::new();
        let mut reexported: BTreeMap<(String, String), BTreeSet<Reexport>> = BTreeMap::new();
        let mut exported_macros = BTreeSet::new();
        let source_files = groups.iter().copied().flatten();
        for file in source_files {
            let items = rust_source::items(&file.file);
            for item in &items {
                index_item(
                    file,
                    item,
                    &mut declared,
                    &mut hidden_declarations,
                    &mut reexported,
                    &mut exported_macros,
                );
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
            exported_macros,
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
    ) -> result::Result<Kind, String> {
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
    ) -> result::Result<(String, String), String> {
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
        if self
            .declared
            .keys()
            .any(|(path, declared)| declared == name && in_scope(path, &scope))
        {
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
        let targets = self.onward_targets(reference, name, hops, onward)?;
        unique_target(targets, name, &scope)
    }

    fn onward_targets(
        &self,
        reference: &str,
        name: &str,
        hops: usize,
        onward: Vec<(&String, &Reexport)>,
    ) -> result::Result<BTreeSet<(String, String)>, String> {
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
        Ok(targets)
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
    ) -> result::Result<bool, String> {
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
        if let Some(hidden) = self.hidden_declaration(name, &scope) {
            return Ok(hidden);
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

    fn hidden_declaration(&self, name: &str, scope: &str) -> Option<bool> {
        let declarations: Vec<&(String, String)> = self
            .declared
            .keys()
            .filter(|(path, declared)| declared == name && in_scope(path, scope))
            .collect();
        if declarations.is_empty() {
            return None;
        }
        Some(declarations.iter().any(|(path, declared)| {
            self.hidden_declarations
                .contains(&((*path).clone(), (*declared).clone()))
        }))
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

fn unique_target(
    targets: BTreeSet<(String, String)>,
    name: &str,
    scope: &str,
) -> result::Result<(String, String), String> {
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

fn index_item(
    file: &SourceFile,
    item: &Item,
    declared: &mut BTreeMap<(String, String), BTreeSet<Kind>>,
    hidden_declarations: &mut BTreeSet<(String, String)>,
    reexported: &mut BTreeMap<(String, String), BTreeSet<Reexport>>,
    exported_macros: &mut BTreeSet<(String, String)>,
) {
    let hidden = is_doc_hidden_item(item);
    for (name, kind) in item_kinds(item) {
        if hidden {
            hidden_declarations.insert((file.path.clone(), name.clone()));
        }
        declared
            .entry((file.path.clone(), name.clone()))
            .or_default()
            .insert(kind);
        if kind == Kind::Macro && !hidden {
            exported_macros.insert((file.path.clone(), name));
        }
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
                .parse_args_with(Punctuated::<Meta, syn::Token![,]>::parse_terminated)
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
            let parsed = attr.parse_args_with(Punctuated::<Meta, syn::Token![,]>::parse_terminated);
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
                TokenTree::Ident(ident) => Some(ident.to_string()),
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
            TokenTree::Punct(punct) if punct.as_char() == '>' => {
                expect_expansion = true;
            }
            TokenTree::Group(group) if expect_expansion => {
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
    let flat: Vec<TokenTree> = tokens.into_iter().collect();
    flat.windows(3)
        .filter_map(|window| {
            let [first, second, third] = window else {
                return None;
            };
            top_level_public_kind(first, second, third)
        })
        .collect()
}

/// The item kind in a `pub <keyword>` token window, if it declares an item.
fn top_level_public_kind(first: &TokenTree, second: &TokenTree, third: &TokenTree) -> Option<Kind> {
    let (TokenTree::Ident(first), TokenTree::Ident(second)) = (first, second) else {
        return None;
    };
    if first != "pub" {
        return None;
    }
    public_keyword_kind(second, third)
}

/// The item kind a `pub <keyword>` introduces, if any.
fn public_keyword_kind(keyword: &proc_macro2::Ident, third: &TokenTree) -> Option<Kind> {
    let third_is_fn = matches!(third, TokenTree::Ident(ident) if ident == "fn");
    match keyword.to_string().as_str() {
        "struct" => Some(Kind::Struct),
        "enum" => Some(Kind::Enum),
        "union" => Some(Kind::Union),
        "trait" => Some(Kind::Trait),
        "type" => Some(Kind::Type),
        "mod" => Some(Kind::Module),
        "fn" => Some(Kind::Fn),
        // `pub const fn` is a function; only a bare `pub const NAME` is a
        // constant, and the same for `pub static`.
        "const" if !third_is_fn => Some(Kind::Const),
        "static" if !third_is_fn => Some(Kind::Static),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{CORE, DERIVE, FACADE, Kind, MAX_HOPS, Sources, Walk};
    use crate::generators::api_links::registry;
    use crate::rust_source::{self, SourceFile};
    use std::collections::{BTreeMap, BTreeSet};

    /// The Rust half, resolved against the real tree.
    fn rust() -> BTreeMap<String, String> {
        super::rust_symbols(&registry::workspace_crates().unwrap()).unwrap()
    }

    /// The three indexed crates, as the generator itself indexes them.
    fn sources() -> Sources {
        let groups: Vec<Vec<SourceFile>> = [FACADE, CORE, DERIVE]
            .into_iter()
            .map(|directory| rust_source::walk(super::GENERATOR, directory).unwrap())
            .collect();
        let borrowed: Vec<&[SourceFile]> = groups.iter().map(Vec::as_slice).collect();
        Sources::index(
            &borrowed,
            registry::workspace_crates().unwrap().into_keys().collect(),
        )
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
        let borrowed: Vec<&[SourceFile]> = groups.iter().map(Vec::as_slice).collect();
        let sources = Sources::index(&borrowed, BTreeSet::from(["fake".to_owned()]));
        let files: BTreeMap<&str, &SourceFile> = groups[0]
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
        walk.exported_macros();
        assert!(walk.unresolved.is_empty(), "{:#?}", walk.unresolved);
        super::disambiguate(walk.collected)
    }

    #[test]
    fn macro_exports_in_private_modules_resolve_at_the_crate_root_only() {
        let rust = synthetic_rust(
            "mod private;",
            &[
                (
                    "crates/fake/src/private.rs",
                    "mod macros; pub struct PrivateItem;",
                ),
                (
                    "crates/fake/src/private/macros.rs",
                    "#[macro_export] macro_rules! exported { () => {}; }\n\
                     #[doc(hidden)] #[macro_export] macro_rules! hidden_export { () => {}; }\n\
                     macro_rules! local { () => {}; }",
                ),
            ],
        );

        assert_eq!(
            rust.get("fake::exported").map(String::as_str),
            Some("fake/macro.exported.html")
        );
        assert!(!rust.contains_key("fake::private"));
        assert!(!rust.contains_key("fake::PrivateItem"));
        assert!(!rust.contains_key("fake::hidden_export"));
        assert!(!rust.contains_key("fake::local"));
    }

    #[test]
    fn a_module_named_prelude_is_walked_like_any_other_module() {
        let rust = synthetic_rust("pub mod prelude { pub struct Example; }", &[]);

        assert_eq!(
            rust.get("fake::prelude").map(String::as_str),
            Some("fake/prelude/index.html")
        );
        assert_eq!(
            rust.get("fake::prelude::Example").map(String::as_str),
            Some("fake/prelude/struct.Example.html")
        );
    }

    #[test]
    fn hidden_declarations_and_reexports_follow_the_documented_boundary() {
        let rust = synthetic_rust(
            "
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
    fn a_hidden_item_in_a_public_module_does_not_leak_through_a_reexport() {
        let rust = synthetic_rust(
            "
                pub mod source;
                pub use crate::source::{Hidden as HiddenAlias, Visible as VisibleAlias};
            ",
            &[(
                "crates/fake/src/source.rs",
                "#[doc(hidden)] pub struct Hidden; pub struct Visible;",
            )],
        );

        assert!(!rust.contains_key("fake::HiddenAlias"));
        assert_eq!(
            rust.get("fake::VisibleAlias").map(String::as_str),
            Some("fake/source/struct.Visible.html")
        );
    }

    #[test]
    fn a_cyclic_reexport_is_reported_once_as_unresolved() {
        let files = vec![SourceFile {
            path: "crates/fake/src/lib.rs".to_owned(),
            file: syn::parse_file(
                "pub use crate::LoopB as LoopA;\n\
                 pub use crate::LoopA as LoopB;\n\
                 pub use crate::LoopA as Public;",
            )
            .unwrap(),
        }];
        let groups = [files];
        let borrowed: Vec<&[SourceFile]> = groups.iter().map(Vec::as_slice).collect();
        let sources = Sources::index(&borrowed, BTreeSet::from(["fake".to_owned()]));
        let files: BTreeMap<&str, &SourceFile> = groups[0]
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

        walk.module(
            "crates/fake/src/lib.rs",
            "fake",
            "fake",
            &groups[0][0].file.items,
        );

        assert_eq!(
            walk.unresolved
                .iter()
                .filter(|detail| detail.starts_with("`fake::Public`"))
                .count(),
            1,
            "{:#?}",
            walk.unresolved
        );
    }

    #[test]
    fn an_inline_intermediate_reexport_keeps_the_canonical_forward_target() {
        let rust = synthetic_rust(
            "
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
            "
                pub mod source;

                pub use crate::source::Intermediate as Intermediate;
                pub use crate::Intermediate as Forward;
            ",
            &[(
                "crates/fake/src/source.rs",
                "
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
            "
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
                "
                    pub use crate::LoopB as LoopA;
                    pub use crate::LoopA as LoopB;
                ",
            )
            .unwrap(),
        }];
        let groups = [files];
        let borrowed: Vec<&[SourceFile]> = groups.iter().map(Vec::as_slice).collect();
        let sources = Sources::index(&borrowed, BTreeSet::from(["fake".to_owned()]));
        let error = sources
            .is_hidden("crates/fake/src/lib.rs", "crate", "LoopA", MAX_HOPS)
            .expect_err("the cycle must remain an unresolved chain");
        assert!(error.contains("longer than"), "{error}");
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
    fn macro_declared_public_items_keep_their_item_kinds() {
        let rust = synthetic_rust(
            "
                macro_rules! declare_const_fn {
                    ($name:ident) => { pub const fn $name() {} };
                }
                macro_rules! declare_const {
                    ($name:ident) => { pub const $name: u32 = 1; };
                }
                macro_rules! declare_static {
                    ($name:ident) => { pub static $name: u32 = 1; };
                }
                macro_rules! declare_enum {
                    ($name:ident) => { pub enum $name {} };
                }
                macro_rules! declare_union {
                    ($name:ident) => { pub union $name { value: u32 } };
                }
                macro_rules! declare_trait {
                    ($name:ident) => { pub trait $name {} };
                }
                macro_rules! declare_type {
                    ($name:ident) => { pub type $name = u32; };
                }
                macro_rules! declare_module {
                    ($name:ident) => { pub mod $name {} };
                }
                macro_rules! declare_function {
                    ($name:ident) => { pub fn $name() {} };
                }
                macro_rules! declare_reexport {
                    ($name:ident) => { pub use other_crate::$name; };
                }

                declare_const_fn!(generated_fn);
                declare_const!(GENERATED_CONST);
                declare_static!(GENERATED_STATIC);
                declare_enum!(GeneratedEnum);
                declare_union!(GeneratedUnion);
                declare_trait!(GeneratedTrait);
                declare_type!(GeneratedType);
                declare_module!(generated_module);
                declare_function!(generated_function);
                declare_reexport!(UnsupportedReexport);
            ",
            &[],
        );

        // The token scan declines to infer a kind from `pub const fn` or
        // `pub use`; neither may be published as a constant or guessed item.
        assert!(!rust.contains_key("fake::generated_fn"));
        assert!(!rust.contains_key("fake::UnsupportedReexport"));
        for (symbol, page) in [
            (
                "fake::GENERATED_CONST",
                "fake/constant.GENERATED_CONST.html",
            ),
            (
                "fake::GENERATED_STATIC",
                "fake/static.GENERATED_STATIC.html",
            ),
            ("fake::GeneratedEnum", "fake/enum.GeneratedEnum.html"),
            ("fake::GeneratedUnion", "fake/union.GeneratedUnion.html"),
            ("fake::GeneratedTrait", "fake/trait.GeneratedTrait.html"),
            ("fake::GeneratedType", "fake/type.GeneratedType.html"),
            ("fake::generated_module", "fake/generated_module/index.html"),
            (
                "fake::generated_function",
                "fake/fn.generated_function.html",
            ),
        ] {
            assert_eq!(rust.get(symbol).map(String::as_str), Some(page), "{symbol}");
        }
    }

    #[test]
    fn conformance_macros_moved_to_private_leaves_keep_their_root_paths() {
        let rust = rust();
        for name in [
            "storage_conformance_tests",
            "lifecycle_conformance_tests",
            "outbox_conformance_tests",
            "lifecycle_state_conformance_tests",
        ] {
            assert_eq!(
                rust.get(&format!("atune_core::{name}")).map(String::as_str),
                Some(format!("atune_core/macro.{name}.html").as_str()),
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
    fn removed_facade_prelude_is_not_in_the_api_map() {
        let rust = rust();
        assert!(!rust.contains_key("atune::prelude"));
        assert!(!rust.keys().any(|key| key.starts_with("atune::prelude::")));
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
    fn a_relative_path_resolves_against_the_module_that_spells_it() {
        // The latent bug: `pub use gp::TvGp;` inside `pub mod pb2` means
        // `crate::pb2::gp`, and the earlier reading resolved it against the crate
        // root, where a *different* `gp` module happens to exist. Unreachable while
        // the walk stopped at the crate root; reachable the moment it did not.
        assert_eq!(
            super::module_dir_of("crates/atune/src/pb2/mod.rs"),
            "crates/atune/src/pb2"
        );
        assert_eq!(
            super::module_dir_of("crates/atune/src/lib.rs"),
            "crates/atune/src"
        );
        assert_eq!(
            super::module_dir_of("crates/atune/src/transfer.rs"),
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
            super::crate_root_of("crates/atune_core/src/study/mod.rs"),
            "crates/atune_core/src"
        );
        assert_eq!(
            super::crate_root_of("crates/atune/src/lib.rs"),
            "crates/atune/src"
        );
    }

    #[test]
    fn a_key_with_one_item_keeps_its_bare_spelling() {
        let mut collected: BTreeMap<String, BTreeSet<(Kind, String)>> = BTreeMap::new();
        collected.insert(
            "atune::Study".to_owned(),
            BTreeSet::from([(Kind::Struct, "atune/struct.Study.html".to_owned())]),
        );
        assert_eq!(
            super::disambiguate(collected)
                .get("atune::Study")
                .map(String::as_str),
            Some("atune/struct.Study.html")
        );
    }
}
