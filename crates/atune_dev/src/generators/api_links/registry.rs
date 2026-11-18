//! Workspace crate classification used by the API link map.

use crate::error::{Error, Result};
use crate::generated_doc;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use toml_edit::DocumentMut;

/// The workspace's crate directory, one manifest per subdirectory.
const CRATES_DIR: &str = "crates";

/// Every workspace crate, and whether it is published to crates.io.
///
/// Read from each manifest's own `publish` key, so the two lists in the map are
/// the tree's answer rather than a copy of a prose list — which was already wrong
/// when this generator was written: it named four `publish = false` crates, and
/// there were six.
pub(super) fn workspace_crates() -> Result<BTreeMap<String, bool>> {
    let mut crates = BTreeMap::new();
    for child in crate_directories()? {
        let (name, published) = read_crate_manifest(&child)?;
        crates.insert(name, published);
    }
    Ok(crates)
}

/// The sorted subdirectories of the workspace crate directory.
fn crate_directories() -> Result<Vec<String>> {
    let directory = generated_doc::repo_root().join(CRATES_DIR);
    let mut directories: Vec<String> = Vec::new();
    let entries = fs::read_dir(&directory).map_err(|io| Error::io(Path::new(CRATES_DIR), io))?;
    for entry in entries {
        let entry = entry.map_err(|io| Error::io(Path::new(CRATES_DIR), io))?;
        if entry
            .file_type()
            .map_err(|io| Error::io(Path::new(CRATES_DIR), io))?
            .is_dir()
        {
            directories.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    // `read_dir` yields in filesystem order, which is neither sorted nor stable
    // across machines, and `--mode check` is a byte comparison.
    directories.sort();
    Ok(directories)
}

/// Read a package name and its crates.io publication setting from one manifest.
fn read_crate_manifest(child: &str) -> Result<(String, bool)> {
    let manifest = format!("{CRATES_DIR}/{child}/Cargo.toml");
    let text = fs::read_to_string(generated_doc::repo_root().join(&manifest))
        .map_err(|io| Error::io(Path::new(&manifest), io))?;
    let document: DocumentMut = text
        .parse()
        .map_err(|error| super::unclassifiable(format!("{manifest} is not valid TOML: {error}")))?;
    let package = document
        .get("package")
        .and_then(toml_edit::Item::as_table_like)
        .ok_or_else(|| super::unclassifiable(format!("{manifest} has no `[package]` table")))?;
    let name = package
        .get("name")
        .and_then(|item| item.as_str())
        .ok_or_else(|| super::unclassifiable(format!("{manifest} has no `package.name`")))?
        .to_owned();
    let published = match package.get("publish") {
        None => true,
        Some(item) => item.as_bool().ok_or_else(|| {
            super::unclassifiable(format!(
                "{manifest}: `publish` is not a boolean, so this generator cannot tell whether \
                 `{name}` reaches docs.rs; teach it the registry-list form before shipping it"
            ))
        })?,
    };
    Ok((name, published))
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
pub(super) fn crates_with_own_tree(crates: &BTreeMap<String, bool>) -> Result<BTreeSet<String>> {
    let mut owned = BTreeSet::new();
    for name in crates.keys() {
        // Manifest paths are the *directory* names, which need not equal the
        // package name; found by re-reading the same directory listing.
        let Some(manifest) = manifest_of(name)? else {
            continue;
        };
        let text = fs::read_to_string(generated_doc::repo_root().join(&manifest))
            .map_err(|io| Error::io(Path::new(&manifest), io))?;
        let document: DocumentMut = text.parse().map_err(|error| {
            super::unclassifiable(format!("{manifest} is not valid TOML: {error}"))
        })?;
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
    let directory = generated_doc::repo_root().join(CRATES_DIR);
    let entries = fs::read_dir(&directory).map_err(|io| Error::io(Path::new(CRATES_DIR), io))?;
    for entry in entries {
        let entry = entry.map_err(|io| Error::io(Path::new(CRATES_DIR), io))?;
        let child = entry.file_name().to_string_lossy().into_owned();
        let manifest = format!("{CRATES_DIR}/{child}/Cargo.toml");
        let Ok(text) = fs::read_to_string(generated_doc::repo_root().join(&manifest)) else {
            continue;
        };
        let Ok(document) = text.parse::<DocumentMut>() else {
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
pub(super) fn check_crates_cover_rust(
    crates: &BTreeMap<String, bool>,
    rust: &BTreeMap<String, String>,
) -> Result<()> {
    for (symbol, path) in rust {
        let crate_name = path.split('/').next().unwrap_or_default();
        if !crates.contains_key(crate_name) {
            return Err(super::unclassifiable(format!(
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
