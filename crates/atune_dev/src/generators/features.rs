//! The `features` generator: `docs/reference/features.md` from the manifests.
//!
//! The source of truth is the `[features]` table of `atune` and `atune_core`,
//! and — this is the point — **the comment block above each feature is its
//! description**. Those comments already exist, are already reviewed with
//! the code that reads the feature, and are already the first thing a
//! maintainer updates; a second description in a documentation page would be
//! the copy that rots.
//!
//! That requirement decides the parser. A serde-shaped `toml` parse produces a
//! value tree, and a comment is not a value: it is discarded before the
//! generator could see it. `toml_edit` keeps it as the key's *leaf decoration*,
//! which is the only way to read what the manifests already say.
//!
//! Fail-closed, like every generator: a feature with no comment block above it is an error
//! naming the feature and the manifest, never a page entry with an empty
//! description.

use crate::error::{Error, Result};
use crate::generated_doc::GeneratedDoc;
use crate::{generated_doc, markdown};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use toml_edit::{DocumentMut, Item, RawString, Table};

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "features";

/// The manifests whose publishable features are documented, facade first: it
/// is the crate a user depends on, and `atune_core`'s two features are
/// forwarded through it.
const MANIFESTS: &[&str] = &["crates/atune/Cargo.toml", "crates/atune_core/Cargo.toml"];

/// Generates the feature reference page.
#[derive(Debug)]
pub struct FeatureMatrix;

impl GeneratedDoc for FeatureMatrix {
    fn path(&self) -> &'static str {
        "docs/reference/features.md"
    }

    fn label(&self) -> &'static str {
        "features"
    }

    fn render(&self) -> Result<String> {
        let mut out = String::new();
        for manifest in MANIFESTS {
            render_manifest(&mut out, manifest)?;
        }
        Ok(out)
    }
}

/// Writes one crate's section.
fn render_manifest(out: &mut String, manifest: &str) -> Result<()> {
    let source = fs::read_to_string(generated_doc::repo_root().join(manifest))
        .map_err(|source| Error::io(Path::new(manifest), source))?;
    let document: DocumentMut = source.parse().map_err(|error| {
        Error::unclassifiable(GENERATOR, format!("{manifest} is not valid TOML: {error}"))
    })?;

    let name = package_name(&document, manifest)?;
    let features = document
        .get("features")
        .and_then(Item::as_table)
        .ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("{manifest} has no `[features]` table, so its features cannot be listed"),
            )
        })?;

    let default = feature_members(features, "default", manifest)?.unwrap_or_default();
    let enabled_by_default = default_closure(features, &default);
    let entries: Vec<&str> = features
        .iter()
        .map(|(key, _)| key)
        .filter(|key| *key != "default")
        .collect();

    let _ = writeln!(out, "## `{name}`\n");
    let _ = writeln!(
        out,
        "`{manifest}` declares {} entries in `[features]`: the `default` set and {} {}.\n",
        entries.len() + 1,
        entries.len(),
        if entries.len() == 1 {
            "feature"
        } else {
            "features"
        }
    );
    let _ = writeln!(
        out,
        "`default = [{}]`, which turns on {}.\n",
        default
            .iter()
            .map(|member| format!("\"{member}\""))
            .collect::<Vec<_>>()
            .join(", "),
        if enabled_by_default.is_empty() {
            "nothing".to_owned()
        } else {
            enabled_by_default
                .iter()
                .map(|member| format!("`{member}`"))
                .collect::<Vec<_>>()
                .join(", ")
        }
    );

    for feature in entries {
        let implies = feature_members(features, feature, manifest)?.ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("`{feature}` in {manifest} is not an array of strings"),
            )
        })?;
        let description = description(features, feature, manifest)?;
        let default_marker = if enabled_by_default.iter().any(|member| member == feature) {
            " (on by default)"
        } else {
            ""
        };

        let _ = writeln!(out, "### `{feature}`{default_marker}\n");
        for paragraph in markdown::paragraphs(&description) {
            let _ = writeln!(out, "{paragraph}\n");
        }
        if implies.is_empty() {
            let _ = writeln!(out, "Enables no other feature and pulls no dependency.\n");
        } else {
            let _ = writeln!(
                out,
                "Enables {}.\n",
                implies
                    .iter()
                    .map(|member| format!("`{member}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    Ok(())
}

/// The `[package] name` of a manifest.
fn package_name(document: &DocumentMut, manifest: &str) -> Result<String> {
    document
        .get("package")
        .and_then(Item::as_table)
        .and_then(|package| package.get("name"))
        .and_then(Item::as_str)
        .map(ToOwned::to_owned)
        .ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("{manifest} has no `[package] name`, so its section cannot be titled"),
            )
        })
}

/// What one feature enables, as written.
///
/// `Ok(None)` means the key is absent or is not an array of strings — the caller
/// decides whether that is fatal, because a missing `default` is legitimate and a
/// non-array feature is not.
fn feature_members(features: &Table, feature: &str, manifest: &str) -> Result<Option<Vec<String>>> {
    let Some(item) = features.get(feature) else {
        return Ok(None);
    };
    let Some(array) = item.as_array() else {
        return Ok(None);
    };
    let mut members = Vec::with_capacity(array.len());
    for value in array {
        let member = value.as_str().ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("`{feature}` in {manifest} enables a non-string value"),
            )
        })?;
        members.push(member.to_owned());
    }
    Ok(Some(members))
}

/// Every feature of *this* crate that `default` turns on, transitively.
///
/// A `dep:…` or `other-crate/feature` member is not a feature of this crate and
/// is not part of the closure; it still appears in the "Enables" line, where it
/// belongs.
fn default_closure(features: &Table, default: &[String]) -> Vec<String> {
    let mut closure: Vec<String> = Vec::new();
    let mut pending: Vec<String> = default.to_vec();
    while let Some(member) = pending.pop() {
        if !features.contains_key(&member) || closure.contains(&member) {
            continue;
        }
        closure.push(member.clone());
        if let Some(array) = features.get(&member).and_then(Item::as_array) {
            for value in array {
                if let Some(next) = value.as_str() {
                    pending.push(next.to_owned());
                }
            }
        }
    }
    // Declaration order, so the page does not depend on the walk.
    let mut ordered: Vec<String> = features
        .iter()
        .map(|(key, _)| key.to_owned())
        .filter(|key| closure.contains(key))
        .collect();
    ordered.retain(|key| key != "default");
    ordered
}

/// The line that ends the published part of a feature's comment.
const MARKER: &str = "--";

/// Is this comment line the split marker — a comment of exactly `--`?
fn is_marker(line: &str) -> bool {
    line.trim() == MARKER
}

/// Is this comment line a section rule — three or more dashes and nothing else?
///
/// A rule introduces a *group* of features, so what precedes it belongs to the
/// group's banner rather than to the feature below it. Three, not two, is what
/// keeps a rule distinguishable from [`is_marker`]'s `--`: the two markers mean
/// opposite things (a rule keeps what is *below* it, the marker keeps what is
/// *above*), so a shape that matched both would silently publish the wrong half.
fn is_rule(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.len() >= 3 && trimmed.chars().all(|character| character == '-')
}

/// The comment block above a feature, as prose — the part above the split marker.
///
/// A feature's comment is written for whoever maintains the flag, and
/// a review caught the consequence on a user-facing page: 19 internal shorthands
/// (design-document section numbers, plan labels, decision ids) and one
/// description that was a note about its own comment's history. The comment is
/// still the right source —
/// it sits next to the code that reads the flag and cannot drift from it — so the
/// fix is a split rather than a second file: everything above a line that is
/// exactly `# --` is published, everything below it is a maintainer note this
/// function drops. One source of truth, in one place, with the audience marked.
///
/// # Errors
///
/// [`Error::Unclassifiable`] when nothing publishable remains — no comment block
/// at all, or a marker with nothing above it. Fail-closed for the same reason
/// a bite test measured: an undescribed feature is a page that lies by omission.
fn description(features: &Table, feature: &str, manifest: &str) -> Result<String> {
    let prefix = features
        .key(feature)
        .and_then(|key| key.leaf_decor().prefix())
        .and_then(RawString::as_str)
        .unwrap_or_default();

    let mut block: Vec<&str> = Vec::new();
    for line in prefix.lines() {
        let line = line.trim();
        if let Some(comment) = line.strip_prefix('#') {
            block.push(comment);
        } else {
            // A blank line ends a comment block: what is above it belongs to
            // whatever is above it, not to this feature.
            block.clear();
        }
    }

    // The split marker, taken *before* the section rule below: a maintainer note may
    // itself contain a rule, and draining to that one would publish the note and
    // drop the description — precisely inverted.
    let carried_a_marker = if let Some(marker) = block.iter().position(|line| is_marker(line)) {
        block.truncate(marker);
        true
    } else {
        false
    };

    // A `# -----` rule introduces a section, not a feature: keep only what comes
    // after the last one. Without this, the first feature of a section inherits
    // the section's banner as its description.
    if let Some(rule) = block.iter().rposition(|line| is_rule(line)) {
        block.drain(..=rule);
    }

    let text = block
        .iter()
        .map(|line| line.strip_prefix(' ').unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n");
    if markdown::one_line(&text).is_empty() {
        let detail = if carried_a_marker {
            "has nothing above its `# --` marker, so every line of its comment is a maintainer \
             note and it has no description; move the reader-facing sentences above the marker"
        } else {
            "has no comment block above it, so it has no description; write one in the manifest — \
             that is where it belongs"
        };
        return Err(Error::unclassifiable(
            GENERATOR,
            format!("`{feature}` in {manifest} {detail}"),
        ));
    }
    Ok(text)
}
