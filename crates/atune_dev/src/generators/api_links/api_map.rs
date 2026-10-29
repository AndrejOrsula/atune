//! The API-link map assembled from its source registries.

use crate::error::Result;
use std::collections::BTreeMap;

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
    /// Every workspace crate, and whether it is published (the two lists).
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
    let crates = super::registry::workspace_crates()?;
    let rust = super::rust::rust_symbols(&crates)?;
    let python = super::python::python_symbols()?;
    let cli = super::cli::cli_symbols()?;
    super::registry::check_crates_cover_rust(&crates, &rust)?;
    Ok(ApiMap {
        crates,
        rust,
        python,
        cli,
    })
}
