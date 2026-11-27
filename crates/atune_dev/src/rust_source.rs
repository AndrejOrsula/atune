//! Reading the workspace's own Rust sources as a registry.
//!
//! Four generators need the same three things — the files under a directory, the
//! items in them, and the doc comment on an item — and `errors` needed the third
//! one already. Doing it once here is what keeps the generators short enough to
//! read, and it puts the two rules that matter in one place:
//!
//! - **Deterministic order.** `read_dir` yields in filesystem order, which is
//!   neither sorted nor stable across machines. Every listing this module returns
//!   is sorted by path, because `--mode check` is a byte comparison.
//! - **Test code is not documentation.** A `#[cfg(test)]` module and a `tests.rs`
//!   file hold doubles — `CountingSampler`, `BrokenStorage`, `AlwaysPrune` — that
//!   implement the public traits and are not public API. They are skipped here so
//!   that no generator has to know they exist.

use crate::error::{Error, Result};
use crate::{generated_doc, markdown};
use std::fs;
use std::path::Path;
use syn::{Attribute, Expr, ExprLit, Item, Lit, Meta};

/// One parsed source file, with the repository-relative path it came from.
#[derive(Debug)]
pub struct SourceFile {
    /// The path, relative to the repository root: what a page may cite.
    pub path: String,
    /// The parsed file.
    pub file: syn::File,
}

/// Parses every `.rs` file under `directory` (repository-relative), recursively.
///
/// Files whose stem is `tests` or ends in `_tests` are skipped: they are test
/// modules, and the doubles in them implement the same public traits as the real
/// thing.
///
/// # Errors
///
/// [`Error::Io`] if the directory cannot be walked and
/// [`Error::Unclassifiable`] if a file does not parse — a generator that reads a
/// registry it cannot parse has no truth to report.
pub fn walk(generator: &'static str, directory: &str) -> Result<Vec<SourceFile>> {
    parse(generator, directory, true)
}

/// Parses every `.rs` file under `directory`, test modules included.
///
/// What the `environment` generator needs: the harness switches it has to classify
/// live in exactly the files [`walk`] skips, and a variable it cannot see is a
/// variable the allow-list cannot classify.
///
/// # Errors
///
/// As [`walk`].
pub fn walk_all(generator: &'static str, directory: &str) -> Result<Vec<SourceFile>> {
    parse(generator, directory, false)
}

/// Walks and parses, with or without the test files.
fn parse(generator: &'static str, directory: &str, skip_tests: bool) -> Result<Vec<SourceFile>> {
    let mut relative: Vec<String> = Vec::new();
    collect(
        generated_doc::repo_root().join(directory).as_path(),
        directory,
        skip_tests,
        &mut relative,
    )?;
    relative.sort();

    let mut parsed = Vec::with_capacity(relative.len());
    for path in relative {
        let source = fs::read_to_string(generated_doc::repo_root().join(&path))
            .map_err(|io| Error::io(Path::new(&path), io))?;
        let file = syn::parse_file(&source).map_err(|error| {
            Error::unclassifiable(generator, format!("{path} does not parse: {error}"))
        })?;
        parsed.push(SourceFile { path, file });
    }
    Ok(parsed)
}

/// Collects `.rs` paths under `absolute`, recording them as `relative/…`.
fn collect(
    absolute: &Path,
    relative: &str,
    skip_tests: bool,
    into: &mut Vec<String>,
) -> Result<()> {
    let entries = fs::read_dir(absolute).map_err(|io| Error::io(Path::new(relative), io))?;
    for entry in entries {
        let entry = entry.map_err(|io| Error::io(Path::new(relative), io))?;
        collect_entry(&entry, relative, skip_tests, into)?;
    }
    Ok(())
}

fn collect_entry(
    entry: &fs::DirEntry,
    relative: &str,
    skip_tests: bool,
    into: &mut Vec<String>,
) -> Result<()> {
    let name = entry.file_name().to_string_lossy().into_owned();
    let child = format!("{relative}/{name}");
    let kind = entry
        .file_type()
        .map_err(|io| Error::io(Path::new(&child), io))?;
    if kind.is_dir() {
        // `target/` under a crate is build output, not source, and parsing a
        // few thousand generated files would be slow and meaningless.
        if name != "target" {
            collect(entry.path().as_path(), &child, skip_tests, into)?;
        }
    } else if let Some(stem) = name.strip_suffix(".rs")
        && (!skip_tests || (stem != "tests" && !stem.ends_with("_tests")))
    {
        into.push(child);
    }
    Ok(())
}

/// Every item in a file, flattened through inline modules.
///
/// A `#[cfg(test)]` module is skipped whole: what is inside it is a test double,
/// not API, and a generator that walked into one would publish it.
#[must_use]
pub fn items(file: &syn::File) -> Vec<&Item> {
    let mut flat = Vec::new();
    push_items(&file.items, true, &mut flat);
    flat
}

/// Every item in a file, test modules included.
///
/// The `environment` generator's counterpart to [`walk_all`], for the same reason.
#[must_use]
pub fn items_including_tests(file: &syn::File) -> Vec<&Item> {
    let mut flat = Vec::new();
    push_items(&file.items, false, &mut flat);
    flat
}

/// Attributes attached to a Rust item.
#[must_use]
pub fn item_attributes(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(item) => &item.attrs,
        Item::Enum(item) => &item.attrs,
        Item::ExternCrate(item) => &item.attrs,
        Item::Fn(item) => &item.attrs,
        Item::ForeignMod(item) => &item.attrs,
        Item::Impl(item) => &item.attrs,
        Item::Macro(item) => &item.attrs,
        Item::Mod(item) => &item.attrs,
        Item::Static(item) => &item.attrs,
        Item::Struct(item) => &item.attrs,
        Item::Trait(item) => &item.attrs,
        Item::TraitAlias(item) => &item.attrs,
        Item::Type(item) => &item.attrs,
        Item::Union(item) => &item.attrs,
        Item::Use(item) => &item.attrs,
        _ => &[],
    }
}

/// Appends `items` and the contents of their inline modules to `flat`.
fn push_items<'a>(items: &'a [Item], skip_tests: bool, flat: &mut Vec<&'a Item>) {
    for item in items {
        if let Item::Mod(module) = item {
            if skip_tests && is_test_gated(&module.attrs) {
                continue;
            }
            if let Some((_, inner)) = &module.content {
                push_items(inner, skip_tests, flat);
            }
        }
        flat.push(item);
    }
}

/// Is this item compiled only for tests (`#[cfg(test)]`)?
#[must_use]
pub fn is_test_gated(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg")
            && attr
                .parse_args::<Meta>()
                .is_ok_and(|meta| meta.path().is_ident("test"))
    })
}

/// The feature named by an item's `#[cfg(feature = "…")]`, if it has one.
///
/// Only the single-feature form is understood. Anything else — an `all(…)`, an
/// `any(…)`, a `not(…)`, a `target_os` — returns `Ok(None)` with the attribute
/// still present, which the caller must treat as unclassifiable rather than as
/// unconditional. Otherwise the page could claim availability the code does not
/// promise.
#[must_use]
pub fn cfg_feature(attrs: &[Attribute]) -> Option<String> {
    attrs.iter().find_map(|attr| {
        if !attr.path().is_ident("cfg") {
            return None;
        }
        let Ok(Meta::NameValue(pair)) = attr.parse_args::<Meta>() else {
            return None;
        };
        if !pair.path.is_ident("feature") {
            return None;
        }
        match &pair.value {
            Expr::Lit(ExprLit {
                lit: Lit::Str(name),
                ..
            }) => Some(name.value()),
            _ => None,
        }
    })
}

/// Does this item carry any `#[cfg(…)]` at all?
#[must_use]
pub fn has_cfg(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| attr.path().is_ident("cfg"))
}

/// The raw lines of a doc comment, one leading space stripped, in source order.
///
/// Kept raw on purpose: a module's `//!` documentation carries headings, tables
/// and lists that a paragraph collapse would destroy.
#[must_use]
pub fn doc_lines(attrs: &[Attribute]) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let doc_attrs = attrs.iter().filter(|attr| attr.path().is_ident("doc"));
    for attr in doc_attrs {
        let Meta::NameValue(pair) = &attr.meta else {
            continue;
        };
        let Expr::Lit(ExprLit {
            lit: Lit::Str(line),
            ..
        }) = &pair.value
        else {
            continue;
        };
        let line = line.value();
        lines.push(line.strip_prefix(' ').unwrap_or(&line).to_owned());
    }
    lines
}

/// A doc comment as Markdown paragraphs, with rustdoc's links rewritten.
///
/// # Errors
///
/// [`Error::Unclassifiable`] on an intra-doc link that
/// [`markdown::strip_intra_doc_links`] cannot classify.
pub fn doc_paragraphs(generator: &'static str, attrs: &[Attribute]) -> Result<Vec<String>> {
    let text = markdown::resolve_reference_links(&doc_lines(attrs).join("\n"));
    let text = markdown::strip_intra_doc_links(generator, &text)?;
    Ok(markdown::paragraphs(&text))
}

/// The first paragraph of a doc comment: the summary line rustdoc shows in a
/// module's item table.
///
/// # Errors
///
/// As [`doc_paragraphs`].
pub fn doc_summary(generator: &'static str, attrs: &[Attribute]) -> Result<Option<String>> {
    Ok(doc_paragraphs(generator, attrs)?.into_iter().next())
}

#[cfg(test)]
mod tests {
    use syn::ImplItem;

    #[test]
    fn the_walk_is_sorted_and_skips_test_modules() {
        let files = super::walk("test", "crates/atune_core/src/scheduler").unwrap();
        let paths: Vec<&str> = files.iter().map(|file| file.path.as_str()).collect();
        let mut sorted = paths.clone();
        sorted.sort_unstable();
        assert_eq!(paths, sorted, "the walk must be deterministic");
        assert!(
            paths.contains(&"crates/atune_core/src/scheduler/freeze_thaw.rs"),
            "{paths:?}"
        );
        assert!(
            !paths.iter().any(|path| path.ends_with("tests.rs")),
            "{paths:?}"
        );
    }

    #[test]
    fn a_cfg_test_module_contributes_no_items() {
        // `scheduler/wrappers.rs` declares `AlwaysPrune` inside `#[cfg(test)]
        // mod tests`, and it implements `Scheduler`. A generator that saw it
        // would publish a test double as a public scheduler.
        let files = super::walk("test", "crates/atune_core/src/scheduler").unwrap();
        let named: Vec<String> = files
            .iter()
            .flat_map(|file| super::items(&file.file))
            .filter_map(|item| match item {
                syn::Item::Struct(declaration) => Some(declaration.ident.to_string()),
                _ => None,
            })
            .collect();
        assert!(named.contains(&"FreezeThaw".to_owned()), "{named:?}");
        assert!(!named.contains(&"AlwaysPrune".to_owned()), "{named:?}");
    }

    #[test]
    fn a_feature_condition_is_read_from_the_re_export() {
        let files = super::walk("test", "crates/atune/src").unwrap();
        let facade = files
            .iter()
            .find(|file| file.path == "crates/atune/src/lib.rs")
            .unwrap();
        let gated: Vec<String> = super::items(&facade.file)
            .into_iter()
            .filter_map(|item| match item {
                syn::Item::Use(use_item) => super::cfg_feature(&use_item.attrs),
                _ => None,
            })
            .collect();
        assert!(gated.contains(&"sqlite".to_owned()), "{gated:?}");
    }

    #[test]
    fn a_summary_is_the_first_paragraph_only() {
        let files = super::walk("test", "crates/atune_core/src/storage").unwrap();
        let mem = files
            .iter()
            .find(|file| file.path == "crates/atune_core/src/storage/mem/mem_storage.rs")
            .unwrap();
        let summary = super::items(&mem.file)
            .into_iter()
            .find_map(|item| match item {
                syn::Item::Struct(declaration) if declaration.ident == "MemStorage" => {
                    Some(super::doc_summary("test", &declaration.attrs).unwrap())
                }
                _ => None,
            })
            .unwrap()
            .unwrap();
        assert!(!summary.contains('\n'), "{summary}");
        assert!(summary.len() > 10, "{summary}");
    }

    #[test]
    fn the_walk_reads_moved_out_of_line_source_files() {
        let files = super::walk("test", "crates/atune_py/src/ownership").unwrap();
        let parked = files
            .iter()
            .find(|file| file.path == "crates/atune_py/src/ownership/parked.rs")
            .expect("the out-of-line ownership module is part of the source tree");
        let constructor = super::items(&parked.file)
            .into_iter()
            .find_map(|item| match item {
                syn::Item::Impl(implementation)
                    if matches!(implementation.self_ty.as_ref(), syn::Type::Path(path)
                        if path.path.is_ident("ParkedTrial")) =>
                {
                    implementation.items.iter().find_map(|item| match item {
                        ImplItem::Fn(method) if method.sig.ident == "try_new" => {
                            Some(method.sig.ident.to_string())
                        }
                        _ => None,
                    })
                }
                _ => None,
            });
        assert_eq!(constructor.as_deref(), Some("try_new"));
    }
}
