//! The `catalog` generator: `docs/reference/catalog.md` from the facade's own
//! module re-export lists.
//!
//! **Which list.** The facade exports its catalogue twice: flat at the crate root
//! (`atune::Random`, the prelude's working set) and again inside
//! `atune::{sampler,scheduler,storage}`. The module lists are the
//! source of truth, because those are the paths the guide links to and the only
//! ones that carry the feature-gated entries — `atune::storage::SqliteStorage`
//! exists, `atune::SqliteStorage` does not.
//!
//! **Why this generator fails rather than reconciles.** The two lists were once
//! measured disagreeing: `FreezeThaw` was exported at the crate root and from the
//! prelude while `atune::scheduler` omitted it, so one spelling of the same type
//! compiled and the other did not. A generator that picked whichever list was
//! longer would have published a plausible page over a real bug — a generator
//! never invents structure the code does not have.
//! So this one checks three invariants before it renders a line, and each is a
//! shape of that same defect:
//!
//! 1. every **implementor** of `Sampler`, `Scheduler` or `Storage` that
//!    `atune_core` re-exports, or that the facade itself defines, appears in the
//!    matching facade module — the check that would have caught `FreezeThaw`;
//! 2. every name the crate root re-exports from an `atune_core` module also
//!    appears in that facade module, so the flat list can never again name
//!    something the module list does not;
//! 3. every name in the prelude is also at the crate root, and every sampler,
//!    scheduler or storage name the crate root re-exports from `atune_core` is
//!    also in the prelude — the two directions of the crate root's own comment
//!    that it "carries exactly the prelude's own names".

use crate::error::{Error, Result};
use crate::generated_doc::GeneratedDoc;
use crate::markdown;
use crate::rust_source::{self, SourceFile};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use syn::{Item, ItemUse, Type, UseTree};

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "catalog";

/// The facade, whose module re-export lists are the source of truth.
const FACADE: &str = "crates/atune/src";

/// The model crate the facade re-exports from.
const CORE: &str = "crates/atune_core/src";

/// One section of the page: a facade module, the trait its entries implement, and
/// the prose that introduces them.
struct Section {
    /// The facade module, e.g. `sampler` — also the `atune::…` path a reader uses.
    module: &'static str,
    /// The trait an entry must implement to belong in this section.
    trait_name: &'static str,
    /// The section's heading.
    heading: &'static str,
    /// One sentence of framing, so a table never stands alone.
    lead: &'static str,
}

/// The three catalogues, in the order the page presents them.
const SECTIONS: &[Section] = &[
    Section {
        module: "sampler",
        trait_name: "Sampler",
        heading: "Samplers",
        lead: "Every type that implements `Sampler`, from `atune::sampler`. Pass one to \
               `StudyBuilder::sampler`; the default is `Random`.",
    },
    Section {
        module: "scheduler",
        trait_name: "Scheduler",
        heading: "Schedulers",
        lead: "Every type that implements `Scheduler`, from `atune::scheduler`. A scheduler \
               decides whether a reporting trial continues, is pruned, is paused or forks; the \
               default is `NopScheduler`, which never stops anything.",
    },
    Section {
        module: "storage",
        trait_name: "Storage",
        heading: "Storage backends",
        lead: "Every type that implements `Storage`, from `atune::storage`. They all pass the same \
               conformance suite, so the choice between them is operational rather than semantic.",
    },
];

/// Generates the sampler/scheduler/storage catalog page.
#[derive(Debug)]
pub struct Catalog;

impl GeneratedDoc for Catalog {
    fn path(&self) -> &'static str {
        "docs/reference/catalog.md"
    }

    fn label(&self) -> &'static str {
        "catalog"
    }

    fn render(&self) -> Result<String> {
        let facade = rust_source::walk(GENERATOR, FACADE)?;
        let core = rust_source::walk(GENERATOR, CORE)?;

        let lib = facade
            .iter()
            .find(|file| file.path == "crates/atune/src/lib.rs")
            .ok_or_else(|| {
                Error::unclassifiable(
                    GENERATOR,
                    format!("{FACADE}/lib.rs is missing, so the facade has no re-export lists"),
                )
            })?;
        let modules = facade_modules(lib);
        let implementors = implementors(&facade, &core);
        let declarations = declarations(&facade, &core);

        check_flat_list_agrees(lib, &modules)?;
        check_prelude_agrees(lib, &modules)?;

        let mut out = String::new();
        for section in SECTIONS {
            render_section(&mut out, section, &modules, &implementors, &declarations)?;
        }
        Ok(out)
    }
}

/// One entry of a facade module's re-export list.
#[derive(Debug, Clone)]
struct Export {
    /// The re-exported name.
    name: String,
    /// The path it comes from, e.g. `atune_core::sampler` or `crate::gp`.
    from: String,
    /// The feature that gates it, when one does.
    feature: Option<String>,
    /// Whether it carries any `#[cfg]` at all — so a gate this generator cannot
    /// read is an error rather than an entry published as unconditional.
    gated: bool,
}

/// A public type declaration: what a summary and a source citation come from.
#[derive(Debug, Clone)]
struct Declaration {
    /// The file it is declared in, repository-relative.
    path: String,
    /// Its first doc paragraph, if it has one and it could be read.
    summary: Option<String>,
    /// Why its doc comment could not be read, when that is what happened.
    ///
    /// Carried rather than discarded. `doc_summary` fails when a doc comment
    /// carries a link the Markdown rewrite refuses to classify, and collapsing that
    /// `Err` into `None` made [`summary_for`] report the one diagnosis that is
    /// certainly wrong — "has no doc comment", about a type whose doc comment is
    /// right there.
    unreadable: Option<String>,
}

/// Every `pub mod` of the facade's `lib.rs`, with its re-export list.
fn facade_modules(lib: &SourceFile) -> BTreeMap<String, Vec<Export>> {
    let mut modules: BTreeMap<String, Vec<Export>> = BTreeMap::new();
    for item in &lib.file.items {
        let Item::Mod(module) = item else { continue };
        let Some((_, items)) = &module.content else {
            continue;
        };
        if rust_source::is_test_gated(&module.attrs) {
            continue;
        }
        let mut exports = Vec::new();
        for inner in items {
            if let Item::Use(use_item) = inner {
                collect_exports(use_item, &mut exports);
            }
        }
        modules.insert(module.ident.to_string(), exports);
    }
    modules
}

/// Flattens one `pub use` into its leaf names, keeping the path and the gate.
fn collect_exports(use_item: &ItemUse, into: &mut Vec<Export>) {
    if !matches!(use_item.vis, syn::Visibility::Public(_)) {
        return;
    }
    let feature = rust_source::cfg_feature(&use_item.attrs);
    let gated = rust_source::has_cfg(&use_item.attrs);
    walk_use_tree(
        &use_item.tree,
        String::new(),
        (feature.as_deref(), gated),
        into,
    );
}

/// Walks a `use` tree, accumulating the module path as it descends.
fn walk_use_tree(
    tree: &UseTree,
    prefix: String,
    gate: (Option<&str>, bool),
    into: &mut Vec<Export>,
) {
    match tree {
        UseTree::Path(path) => {
            let next = if prefix.is_empty() {
                path.ident.to_string()
            } else {
                format!("{prefix}::{}", path.ident)
            };
            walk_use_tree(&path.tree, next, gate, into);
        }
        UseTree::Group(group) => {
            for item in &group.items {
                walk_use_tree(item, prefix.clone(), gate, into);
            }
        }
        UseTree::Name(name) => into.push(Export {
            name: name.ident.to_string(),
            from: prefix,
            feature: gate.0.map(str::to_owned),
            gated: gate.1,
        }),
        UseTree::Rename(rename) => into.push(Export {
            name: rename.rename.to_string(),
            from: prefix,
            feature: gate.0.map(str::to_owned),
            gated: gate.1,
        }),
        UseTree::Glob(_) => {}
    }
}

/// Every `pub` type in the two crates that implements one of the catalogued
/// traits, as `trait name → type names`.
///
/// A non-`pub` type is skipped: `AlwaysPrune`, `CountingSampler` and
/// `BrokenStorage` all implement these traits and are test doubles, not API.
fn implementors(facade: &[SourceFile], core: &[SourceFile]) -> BTreeMap<String, BTreeSet<String>> {
    let public: BTreeSet<String> = facade
        .iter()
        .chain(core)
        .flat_map(|file| rust_source::items(&file.file))
        .filter_map(public_type_name)
        .collect();

    let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for file in facade.iter().chain(core) {
        for item in rust_source::items(&file.file) {
            let Item::Impl(block) = item else { continue };
            let Some((path, _)) = &block.trait_ else {
                continue;
            };
            let Some(trait_name) = path.segments.last().map(|last| last.ident.to_string()) else {
                continue;
            };
            if !SECTIONS
                .iter()
                .any(|section| section.trait_name == trait_name)
            {
                continue;
            }
            let Type::Path(self_type) = block.self_ty.as_ref() else {
                continue;
            };
            let Some(name) = self_type
                .path
                .segments
                .last()
                .map(|last| last.ident.to_string())
            else {
                continue;
            };
            if public.contains(&name) {
                found.entry(trait_name).or_default().insert(name);
            }
        }
    }
    found
}

/// The name of a `pub` struct, enum or type alias.
fn public_type_name(item: &Item) -> Option<String> {
    let (vis, ident) = match item {
        Item::Struct(declaration) => (&declaration.vis, &declaration.ident),
        Item::Enum(declaration) => (&declaration.vis, &declaration.ident),
        Item::Type(declaration) => (&declaration.vis, &declaration.ident),
        _ => return None,
    };
    matches!(vis, syn::Visibility::Public(_)).then(|| ident.to_string())
}

/// Every public type declaration in the two crates, by name.
///
/// A name declared twice — `Cursor` is both a storage cursor and a study cursor —
/// maps to both, and the caller disambiguates by the directory the re-export
/// points at.
fn declarations(facade: &[SourceFile], core: &[SourceFile]) -> BTreeMap<String, Vec<Declaration>> {
    let mut declarations: BTreeMap<String, Vec<Declaration>> = BTreeMap::new();
    for file in facade.iter().chain(core) {
        for item in rust_source::items(&file.file) {
            let Some(name) = public_type_name(item) else {
                continue;
            };
            let attrs = match item {
                Item::Struct(declaration) => &declaration.attrs,
                Item::Enum(declaration) => &declaration.attrs,
                Item::Type(declaration) => &declaration.attrs,
                _ => continue,
            };
            // A doc comment that cannot be rewritten is not fatal *here*: the
            // summary is only used for entries the page actually lists, so a type
            // nobody asked about must not stop the run. The failure is kept, not
            // dropped — `summary_for` reports it against the named catalog entry
            // if that entry turns out to be listed, which is the whole reason
            // deferring it is safe.
            let (summary, unreadable) = match rust_source::doc_summary(GENERATOR, attrs) {
                Ok(summary) => (summary, None),
                Err(error) => (None, Some(error.to_string())),
            };
            declarations.entry(name).or_default().push(Declaration {
                path: file.path.clone(),
                summary,
                unreadable,
            });
        }
    }
    declarations
}

/// Writes one catalogue.
fn render_section(
    out: &mut String,
    section: &Section,
    modules: &BTreeMap<String, Vec<Export>>,
    implementors: &BTreeMap<String, BTreeSet<String>>,
    declarations: &BTreeMap<String, Vec<Declaration>>,
) -> Result<()> {
    let exports = modules.get(section.module).ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!(
                "the facade declares no `pub mod {}`, so the module list for the {} \
                 catalogue does not exist",
                section.module, section.heading
            ),
        )
    })?;
    let empty = BTreeSet::new();
    let expected = implementors.get(section.trait_name).unwrap_or(&empty);

    let listed: BTreeSet<&str> = exports.iter().map(|export| export.name.as_str()).collect();
    let missing: Vec<&String> = expected
        .iter()
        .filter(|name| !listed.contains(name.as_str()))
        .collect();
    if let Some(name) = missing.first() {
        return Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`{name}` implements `{}` and is public, but `atune::{}` does not re-export it, so \
                 the catalogue and the code disagree ({} such: {}); add it to the `pub use` list in \
                 crates/atune/src/lib.rs — this page is generated from that list and will not \
                 invent an entry the facade does not export",
                section.trait_name,
                section.module,
                missing.len(),
                missing
                    .iter()
                    .map(|name| format!("`{name}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }

    // By name, not in declaration order: a reference is read by name, and the
    // module's own order puts the feature-gated re-exports first because that is
    // where rustfmt keeps their attributes.
    let mut entries: Vec<&Export> = exports
        .iter()
        .filter(|export| expected.contains(&export.name))
        .collect();
    entries.sort_by(|left, right| left.name.cmp(&right.name));

    let _ = writeln!(out, "## {}\n", section.heading);
    let _ = writeln!(
        out,
        "{}\n",
        markdown::one_line(&format!(
            "{} There are {} today, and each row's description is that type's own rustdoc summary.",
            section.lead,
            entries.len()
        ))
    );
    let _ = writeln!(out, "| Type | Path | Feature | What it does |");
    let _ = writeln!(out, "|---|---|---|---|");
    for entry in entries {
        let summary = summary_for(entry, declarations)?;
        let _ = writeln!(
            out,
            "| `{}` | `atune::{}::{}` | {} | {} |",
            entry.name,
            section.module,
            entry.name,
            feature_cell(entry)?,
            cell(&summary)
        );
    }
    out.push('\n');
    Ok(())
}

/// How a table cell says which feature gates an entry.
///
/// # Errors
///
/// [`Error::Unclassifiable`] for a `#[cfg]` that is not a single
/// `feature = "…"` — an `all(…)`, a `target_os`, a `not(…)`. Publishing such an
/// entry as "always" would be inventing an availability the code does not promise,
/// and the right answer is a documentation decision rather than a guess.
fn feature_cell(entry: &Export) -> Result<String> {
    match (&entry.feature, entry.gated) {
        (Some(feature), _) => Ok(format!("`{feature}`")),
        (None, false) => Ok("always".to_owned()),
        (None, true) => Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "the re-export of `{}` carries a `#[cfg]` that is not a single `feature = \"…\"`; \
                 teach the `catalog` generator how to show that condition before shipping it",
                entry.name
            ),
        )),
    }
}

/// Escapes a summary for a table cell.
///
/// A `|` inside one would end the cell and shift every column after it, which is
/// the kind of breakage that looks like a documentation typo rather than a
/// generator bug.
fn cell(text: &str) -> String {
    markdown::one_line(text).replace('|', "\\|")
}

/// The rustdoc summary of one entry, resolved against the module it comes from.
///
/// # Errors
///
/// [`Error::Unclassifiable`] when the entry's type cannot be found or has no doc
/// comment. Both are fail-closed on purpose: an entry with an empty description is
/// a page that lies by omission, and `missing_docs` means the doc comment is
/// already mandatory.
fn summary_for(
    entry: &Export,
    declarations: &BTreeMap<String, Vec<Declaration>>,
) -> Result<String> {
    let scope = scope_of(&entry.from);
    let candidates = declarations.get(&entry.name).ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!(
                "`{}::{}` is re-exported by the facade but no `pub` type of that name is declared \
                 in crates/atune_core/src or crates/atune/src",
                entry.from, entry.name
            ),
        )
    })?;
    let scoped: Vec<&Declaration> = candidates
        .iter()
        .filter(|declaration| declaration.path.starts_with(&scope))
        .collect();
    let declaration = match scoped.as_slice() {
        [single] => *single,
        [] => {
            return Err(Error::unclassifiable(
                GENERATOR,
                format!(
                    "`{}::{}` resolves to no declaration under `{scope}`; the re-export and the \
                     type have moved apart",
                    entry.from, entry.name
                ),
            ));
        }
        many => {
            return Err(Error::unclassifiable(
                GENERATOR,
                format!(
                    "`{}::{}` resolves to {} declarations under `{scope}` ({}); the catalog will \
                     not guess which one it documents",
                    entry.from,
                    entry.name,
                    many.len(),
                    many.iter()
                        .map(|declaration| declaration.path.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
        }
    };
    if let Some(reason) = &declaration.unreadable {
        return Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`{}` in {} has a doc comment the catalog cannot rewrite: {reason}",
                entry.name, declaration.path
            ),
        ));
    }
    declaration.summary.clone().ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!(
                "`{}` in {} has no doc comment, so the catalog has no description for it",
                entry.name, declaration.path
            ),
        )
    })
}

/// The directory a re-export's path names, so a name can be resolved without
/// guessing between two same-named types.
fn scope_of(from: &str) -> String {
    let mut scope = match from.split("::").next() {
        Some("crate") => "crates/atune/src".to_owned(),
        Some("atune_core") => "crates/atune_core/src".to_owned(),
        _ => "crates".to_owned(),
    };
    for segment in from.split("::").skip(1) {
        scope.push('/');
        scope.push_str(segment);
    }
    scope
}

/// Invariant 2: the crate root's flat list may not name anything its module does
/// not.
///
/// # Errors
///
/// [`Error::Unclassifiable`] naming the name, the flat path and the module it is
/// missing from. This is that defect stated as a rule: `atune::FreezeThaw`
/// resolved while `atune::scheduler::FreezeThaw` did not.
fn check_flat_list_agrees(lib: &SourceFile, modules: &BTreeMap<String, Vec<Export>>) -> Result<()> {
    for item in &lib.file.items {
        let Item::Use(use_item) = item else { continue };
        let mut flat = Vec::new();
        collect_exports(use_item, &mut flat);
        for export in flat {
            // Only the `atune_core::<module>::<name>` shape is checked: a path
            // with no module segment (`atune_core::{Error, Result}`) names no
            // facade module, and `atune_derive::Space` is not a re-export of a
            // module list at all.
            let Some(module) = export.from.strip_prefix("atune_core::") else {
                continue;
            };
            let Some(listed) = modules.get(module) else {
                continue;
            };
            if !listed.iter().any(|entry| entry.name == export.name) {
                return Err(Error::unclassifiable(
                    GENERATOR,
                    format!(
                        "the crate root re-exports `atune_core::{module}::{}` but `atune::{module}` \
                         does not, so `atune::{}` resolves and `atune::{module}::{}` does not; the \
                         two lists must agree before either can be documented",
                        export.name, export.name, export.name
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Invariant 3: the prelude and the crate root carry the same names.
///
/// Both directions are checked, the second only for the catalogued seams. The
/// crate root's own comment says it "carries exactly the prelude's own names
/// (minus `Arc`)": so a prelude name missing from the root is an error, and so is
/// a sampler, scheduler or storage the root re-exports from `atune_core` that the
/// prelude omits — `use atune::prelude::*;` would then miss an algorithm that
/// `atune::Name` reaches. The reverse direction stops at those three modules
/// because the root also lifts helpers the comment does not mean
/// (`open_storage`, `auto_sampler`, the user-attribute names), which are not
/// algorithms and are not on this page.
///
/// # Errors
///
/// [`Error::Unclassifiable`] naming the name and the list it is missing from.
fn check_prelude_agrees(lib: &SourceFile, modules: &BTreeMap<String, Vec<Export>>) -> Result<()> {
    let Some(prelude) = modules.get("prelude") else {
        return Ok(());
    };
    let mut root: Vec<Export> = Vec::new();
    for item in &lib.file.items {
        if let Item::Use(use_item) = item {
            collect_exports(use_item, &mut root);
        }
    }
    let root_names: BTreeSet<&str> = root.iter().map(|export| export.name.as_str()).collect();
    for export in prelude {
        // `Arc` is `std`'s and is in the prelude on purpose (every seam is
        // injected as `Arc<dyn _>`); the crate root deliberately omits it.
        if export.name == "Arc" || root_names.contains(export.name.as_str()) {
            continue;
        }
        return Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`atune::prelude::{}` is not re-exported at the crate root, though the root's own \
                 comment says it carries exactly the prelude's names; reconcile the two lists",
                export.name
            ),
        ));
    }
    let prelude_names: BTreeSet<&str> = prelude.iter().map(|export| export.name.as_str()).collect();
    for export in &root {
        let Some(module) = export.from.strip_prefix("atune_core::") else {
            continue;
        };
        if !SECTIONS.iter().any(|section| section.module == module)
            || prelude_names.contains(export.name.as_str())
        {
            continue;
        }
        return Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "the crate root re-exports `atune_core::{module}::{}` but `atune::prelude` does \
                 not, though the root's own comment says it carries exactly the prelude's names; \
                 reconcile the two lists",
                export.name
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        Catalog, Declaration, Export, GENERATOR, cell, check_prelude_agrees, facade_modules,
        implementors, scope_of, summary_for,
    };
    use crate::generated_doc::GeneratedDoc;
    use crate::rust_source::{self, SourceFile};
    use std::collections::BTreeMap;

    /// A facade `lib.rs` stand-in, parsed from `source`.
    fn lib_rs(source: &str) -> SourceFile {
        SourceFile {
            path: "crates/atune/src/lib.rs".to_owned(),
            file: syn::parse_file(source).unwrap(),
        }
    }

    #[test]
    fn the_prelude_and_the_root_must_carry_the_same_algorithms() {
        let agreeing = lib_rs(
            "pub use atune_core::sampler::{Random, Tpe};\n\
             pub use atune_core::validate_user_attr_key;\n\
             pub mod prelude {\n\
                 pub use std::sync::Arc;\n\
                 pub use atune_core::sampler::{Random, Tpe};\n\
             }",
        );
        check_prelude_agrees(&agreeing, &facade_modules(&agreeing)).unwrap();

        // A prelude name the root lacks: the original direction.
        let short_root = lib_rs(
            "pub use atune_core::sampler::Random;\n\
             pub mod prelude { pub use atune_core::sampler::{Random, Tpe}; }",
        );
        let error = check_prelude_agrees(&short_root, &facade_modules(&short_root))
            .unwrap_err()
            .to_string();
        assert!(error.contains("`atune::prelude::Tpe`"), "{error}");

        // A root algorithm the prelude lacks, for each catalogued seam.
        for (module, name) in [
            ("sampler", "Nsga2"),
            ("scheduler", "FreezeThaw"),
            ("storage", "MemStorage"),
        ] {
            let short_prelude = lib_rs(&format!(
                "pub use atune_core::sampler::Random;\n\
                 pub use atune_core::{module}::{name};\n\
                 pub mod prelude {{ pub use atune_core::sampler::Random; }}"
            ));
            let error = check_prelude_agrees(&short_prelude, &facade_modules(&short_prelude))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!("`atune_core::{module}::{name}`")),
                "{error}"
            );
        }
    }

    #[test]
    fn the_facade_prelude_and_root_agree() {
        let facade = rust_source::walk(GENERATOR, "crates/atune/src").unwrap();
        let lib = facade
            .iter()
            .find(|file| file.path == "crates/atune/src/lib.rs")
            .unwrap();
        check_prelude_agrees(lib, &facade_modules(lib)).unwrap();
    }

    #[test]
    fn a_doc_comment_that_cannot_be_rewritten_is_not_reported_as_a_missing_one() {
        // `doc_summary(…).unwrap_or_default()` collapsed an `Err` into `None`, and
        // the only diagnosis left downstream was the one that is certainly wrong:
        // "has no doc comment", about a type whose doc comment is right there. The
        // comment beside it claimed `summary_for` re-read the source — it reads this
        // cached value.
        let entry = Export {
            name: "Storage".to_owned(),
            from: "atune_core::storage".to_owned(),
            feature: None,
            gated: false,
        };
        let mut declarations: BTreeMap<String, Vec<Declaration>> = BTreeMap::new();
        declarations.insert(
            "Storage".to_owned(),
            vec![Declaration {
                path: "crates/atune_core/src/storage/mod.rs".to_owned(),
                summary: None,
                unreadable: Some("a link it cannot classify".to_owned()),
            }],
        );
        let error = summary_for(&entry, &declarations).unwrap_err().to_string();
        assert!(error.contains("cannot rewrite"), "{error}");
        assert!(error.contains("a link it cannot classify"), "{error}");
        assert!(!error.contains("has no doc comment"), "{error}");

        // …and a genuinely undocumented type still says exactly that.
        declarations.get_mut("Storage").unwrap()[0].unreadable = None;
        let error = summary_for(&entry, &declarations).unwrap_err().to_string();
        assert!(error.contains("has no doc comment"), "{error}");
    }

    #[test]
    fn every_catalogued_trait_has_its_implementors_listed() {
        // The invariant turns into a gate: what implements the trait and what
        // the facade module exports must be the same set of names.
        let facade = rust_source::walk(GENERATOR, "crates/atune/src").unwrap();
        let core = rust_source::walk(GENERATOR, "crates/atune_core/src").unwrap();
        let found = implementors(&facade, &core);
        let schedulers = &found["Scheduler"];
        assert!(schedulers.contains("FreezeThaw"), "{schedulers:?}");
        assert!(schedulers.contains("Pbt"), "{schedulers:?}");
        // A test double, and a private one, so it must not be here.
        assert!(!schedulers.contains("AlwaysPrune"), "{schedulers:?}");

        let lib = facade
            .iter()
            .find(|file| file.path == "crates/atune/src/lib.rs")
            .unwrap();
        let modules = facade_modules(lib);
        let listed: Vec<&str> = modules["scheduler"]
            .iter()
            .map(|export| export.name.as_str())
            .collect();
        for name in schedulers {
            assert!(
                listed.contains(&name.as_str()),
                "{name} missing from {listed:?}"
            );
        }
    }

    #[test]
    fn the_page_lists_the_feature_gated_backends() {
        let rendered = Catalog.render().unwrap();
        for expected in [
            "| `Random` |",
            "| `FreezeThaw` |",
            "| `JournalStorage` |",
            "| `SqliteStorage` |",
        ] {
            assert!(rendered.contains(expected), "{expected} missing");
        }
        assert!(rendered.contains("`sqlite`"), "the feature gate is shown");
        assert!(
            !rendered.contains("| `Decision` |"),
            "a non-implementor is not a catalog entry"
        );
    }

    #[test]
    fn a_pipe_in_a_summary_cannot_break_the_table() {
        assert_eq!(cell("a | b"), "a \\| b");
    }

    #[test]
    fn a_re_export_path_resolves_to_its_directory() {
        assert_eq!(
            scope_of("atune_core::sampler"),
            "crates/atune_core/src/sampler"
        );
        assert_eq!(scope_of("crate::gp"), "crates/atune/src/gp");
    }
}
