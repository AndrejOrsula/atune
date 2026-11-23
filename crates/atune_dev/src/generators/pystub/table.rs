//! Annotation table parsing and live-surface coverage checks.

use super::introspection::{MemberKind, ModuleSurface};
use super::python_stub::{GENERATOR, StubModule, TABLE};
use crate::error::{Error, Result};
use crate::generated_doc;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use toml_edit::DocumentMut;

// ---------------------------------------------------------------------------
// The annotation table
// ---------------------------------------------------------------------------

/// The annotations pyo3 cannot supply, read from [`TABLE`].
#[derive(Debug, Default)]
pub(super) struct TypeTable {
    /// Candidate import lines emitted at the top of each stub, in order. Names
    /// unused by that module are removed before rendering so strict checkers do
    /// not report imports needed only by a sibling stub.
    pub(super) imports: Vec<String>,
    /// Candidate lines emitted after the imports (type variables, aliases).
    pub(super) prelude: Vec<String>,
    /// Module members that are themselves modules, and the generated output path
    /// that owns each sibling's annotations.
    pub(super) submodules: BTreeMap<String, String>,
    /// Module-level constants (`atune.__version__`), keyed by dotted path.
    pub(super) constants: BTreeMap<String, String>,
    /// One entry per callable or property, keyed by its dotted path.
    pub(super) symbols: BTreeMap<String, SymbolTypes>,
}

/// One callable's (or property's) annotations.
#[derive(Debug, Default)]
pub(super) struct SymbolTypes {
    /// The return annotation.
    pub(super) returns: String,
    /// One annotation per parameter, keyed by name.
    pub(super) params: BTreeMap<String, String>,
}

/// Live names collected before checking the annotation table's coverage.
#[derive(Debug, Default)]
struct LiveCoverage {
    required: BTreeSet<String>,
    constants: BTreeSet<String>,
    aliases: BTreeMap<String, String>,
    types: BTreeSet<String>,
}

impl TypeTable {
    /// Reads and validates [`TABLE`].
    pub(super) fn load() -> Result<Self> {
        let path = generated_doc::repo_root().join(TABLE);
        let text =
            fs::read_to_string(&path).map_err(|source| Error::io(Path::new(TABLE), source))?;
        let document: DocumentMut = text.parse().map_err(|error| {
            super::python_stub::unclassifiable(format!("{TABLE} is not valid TOML: {error}"))
        })?;

        Self::from_document(&document)
    }

    fn from_document(document: &DocumentMut) -> Result<Self> {
        let mut table = Self::default();
        for (key, item) in document.iter() {
            Self::load_entry(&mut table, key, item)?;
        }
        Ok(table)
    }

    fn load_entry(table: &mut Self, key: &str, item: &toml_edit::Item) -> Result<()> {
        match key {
            "stub" => Self::load_stub(table, item),
            "submodules" => load_string_table(&mut table.submodules, item, "submodules"),
            "constants" => load_string_table(&mut table.constants, item, "constants"),
            "symbols" => Self::load_symbols(table, item),
            other => Err(super::python_stub::unclassifiable(format!(
                "{TABLE}: unknown top-level key `{other}`; expected `stub`, `submodules`, \
                 `constants` or `symbols`"
            ))),
        }
    }

    fn load_stub(table: &mut Self, item: &toml_edit::Item) -> Result<()> {
        table.imports = string_array(item, "stub.imports", "imports")?;
        table.prelude = string_array(item, "stub.prelude", "prelude")?;
        Ok(())
    }

    fn load_symbols(table: &mut Self, item: &toml_edit::Item) -> Result<()> {
        let entries = item.as_table().ok_or_else(|| {
            super::python_stub::unclassifiable(format!("{TABLE}: `symbols` must be a table"))
        })?;
        for (dotted, entry) in entries {
            table
                .symbols
                .insert(dotted.to_owned(), Self::symbol(dotted, entry)?);
        }
        Ok(())
    }

    /// Reads one `[symbols."…"]` entry.
    fn symbol(dotted: &str, entry: &toml_edit::Item) -> Result<SymbolTypes> {
        let entry = entry.as_table_like().ok_or_else(|| {
            super::python_stub::unclassifiable(format!(
                "{TABLE}: `symbols.\"{dotted}\"` must be a table"
            ))
        })?;
        let returns = Self::symbol_returns(entry, dotted)?;
        let params = Self::symbol_params(entry, dotted)?;
        Self::validate_symbol_keys(entry, dotted)?;
        Ok(SymbolTypes { returns, params })
    }

    fn symbol_returns(entry: &dyn toml_edit::TableLike, dotted: &str) -> Result<String> {
        entry
            .get("returns")
            .ok_or_else(|| {
                super::python_stub::unclassifiable(format!(
                    "{TABLE}: `symbols.\"{dotted}\"` has no `returns` annotation"
                ))
            })
            .and_then(|item| string_value(item, dotted))
    }

    fn symbol_params(
        entry: &dyn toml_edit::TableLike,
        dotted: &str,
    ) -> Result<BTreeMap<String, String>> {
        let mut params = BTreeMap::new();
        if let Some(item) = entry.get("params") {
            let listed = item.as_table_like().ok_or_else(|| {
                super::python_stub::unclassifiable(format!(
                    "{TABLE}: `symbols.\"{dotted}\".params` must be a table"
                ))
            })?;
            for (name, annotation) in listed.iter() {
                params.insert(name.to_owned(), string_value(annotation, dotted)?);
            }
        }
        Ok(params)
    }

    fn validate_symbol_keys(entry: &dyn toml_edit::TableLike, dotted: &str) -> Result<()> {
        for (key, _) in entry.iter() {
            if key != "returns" && key != "params" {
                return Err(super::python_stub::unclassifiable(format!(
                    "{TABLE}: `symbols.\"{dotted}\"` has an unknown key `{key}`; expected \
                     `returns` and `params`"
                )));
            }
        }
        Ok(())
    }

    /// Fails on a symbol with no entry, and on an entry with no symbol.
    pub(super) fn check_coverage(&self, surfaces: &[ModuleSurface]) -> Result<()> {
        let live = self.collect_live_coverage(surfaces)?;
        Self::check_alias_coverage(&live.aliases, &live.types)?;
        self.check_symbol_coverage(&live.required)?;
        self.check_constant_coverage(&live.constants)?;
        self.check_submodule_coverage(surfaces)?;
        // Inline-typed source has no generated stub, but its parameters must
        // pass the same missing/stale annotation checks as rendered callables.
        let optuna_surfaces = surfaces
            .iter()
            .filter(|surface| surface.dotted == "atune.optuna");
        for surface in optuna_surfaces {
            for member in &surface.members {
                let dotted = format!("{}.{}", surface.dotted, member.name);
                super::render::callable_block(self, &dotted, member, 0)?;
            }
        }
        Ok(())
    }

    /// Collects live names while preserving module and member traversal order.
    fn collect_live_coverage(&self, surfaces: &[ModuleSurface]) -> Result<LiveCoverage> {
        let mut live = LiveCoverage::default();
        for surface in surfaces {
            for member in &surface.members {
                Self::collect_live_member(self, surface, member, &mut live)?;
            }
        }
        Ok(live)
    }

    fn collect_live_member(
        &self,
        surface: &ModuleSurface,
        member: &super::introspection::Member,
        live: &mut LiveCoverage,
    ) -> Result<()> {
        match &member.kind {
            MemberKind::Submodule => {
                if !self.submodules.contains_key(&member.name) {
                    return Err(missing(
                        &format!("{}.{}", surface.dotted, member.name),
                        "submodules",
                    ));
                }
            }
            MemberKind::Constant => {
                let dotted = format!("{}.{}", surface.dotted, member.name);
                if !self.constants.contains_key(&dotted) {
                    return Err(missing(&dotted, "constants"));
                }
                live.constants.insert(dotted);
            }
            // An enum's members carry their own values, read off the live
            // class, so there is nothing for the table to say about them:
            // the annotation `COMPLETE: str` is derivable from the class's
            // own `_member_type_`. Nothing is required, and nothing is
            // silently degraded to `Any` either.
            MemberKind::Enum { .. } => {
                live.types
                    .insert(format!("{}.{}", surface.dotted, member.name));
            }
            // An alias has no callable/property annotations of its own,
            // but it is still part of the live surface. Keep it in this
            // coverage pass and verify its canonical target below rather
            // than allowing alias exports to disappear unnoticed.
            MemberKind::Alias { target } => {
                live.aliases.insert(
                    format!("{}.{}", surface.dotted, member.name),
                    target.clone(),
                );
            }
            MemberKind::Callable { .. } | MemberKind::Property => {
                live.required
                    .insert(format!("{}.{}", surface.dotted, member.name));
            }
            MemberKind::Class { members, .. } => {
                Self::collect_live_class(surface, &member.name, members, live);
            }
        }
        Ok(())
    }

    fn collect_live_class(
        surface: &ModuleSurface,
        name: &str,
        members: &[super::introspection::Member],
        live: &mut LiveCoverage,
    ) {
        live.types.insert(format!("{}.{}", surface.dotted, name));
        for nested in members {
            live.required
                .insert(format!("{}.{}.{}", surface.dotted, name, nested.name));
        }
    }

    /// Verifies that aliases point to canonical live classes.
    fn check_alias_coverage(
        aliases: &BTreeMap<String, String>,
        types: &BTreeSet<String>,
    ) -> Result<()> {
        for (alias, target) in aliases {
            if !types.contains(target) {
                return Err(super::python_stub::unclassifiable(format!(
                    "`{alias}` aliases `{target}`, but the target is not a canonical live class"
                )));
            }
        }
        Ok(())
    }

    /// Verifies required symbols and rejects stale symbol annotations.
    fn check_symbol_coverage(&self, required: &BTreeSet<String>) -> Result<()> {
        for dotted in required {
            let Some(entry) = self.symbols.get(dotted) else {
                return Err(missing(dotted, "symbols"));
            };
            let _ = entry;
        }
        for dotted in self.symbols.keys() {
            if !required.contains(dotted) {
                return Err(super::python_stub::unclassifiable(format!(
                    "`{dotted}` is in {TABLE} but not in the live module; delete the entry (a \
                     stale annotation would be silently reused by the next binding of that name)"
                )));
            }
        }
        Ok(())
    }

    /// Rejects stale module-level constant annotations.
    fn check_constant_coverage(&self, constants: &BTreeSet<String>) -> Result<()> {
        for dotted in self.constants.keys() {
            if !constants.contains(dotted) {
                return Err(super::python_stub::unclassifiable(format!(
                    "`{dotted}` is in {TABLE}'s `[constants]` but is not a module-level constant \
                     in the live module; delete the entry"
                )));
            }
        }
        Ok(())
    }

    /// Verifies sibling module entries and their generated output mappings.
    fn check_submodule_coverage(&self, surfaces: &[ModuleSurface]) -> Result<()> {
        for (name, path) in &self.submodules {
            let known = surfaces.iter().any(|surface| {
                surface.members.iter().any(|member| {
                    matches!(member.kind, MemberKind::Submodule) && &member.name == name
                })
            });
            if !known {
                return Err(super::python_stub::unclassifiable(format!(
                    "`{name}` is in {TABLE}'s `[submodules]` but no module exports it; delete the \
                     entry"
                )));
            }
            let expected = match name.as_str() {
                "samplers" => StubModule::Samplers.path(),
                "schedulers" => StubModule::Schedulers.path(),
                "pb2" => StubModule::Pb2.path(),
                _ => {
                    return Err(super::python_stub::unclassifiable(format!(
                        "`{name}` is in {TABLE}'s `[submodules]` but has no known generated output; add an explicit output mapping"
                    )));
                }
            };
            if path != expected {
                return Err(super::python_stub::unclassifiable(format!(
                    "`{name}` in {TABLE}'s `[submodules]` points to `{path}`, but its generated \
                     output is `{expected}`"
                )));
            }
        }
        Ok(())
    }
}

/// The error a symbol with no table entry fails with.
pub(super) fn missing(dotted: &str, section: &str) -> Error {
    Error::unclassifiable(
        GENERATOR,
        format!(
            "`{dotted}` is in the live `atune` module but has no type annotation.\n\
             hint: add it to {TABLE}, under `[{section}]`:\n\
             hint:   [symbols.\"{dotted}\"]\n\
             hint:   returns = \"…\"\n\
             hint:   params = {{ … }}\n\
             hint: an unannotated binding is never emitted as `Any` — that is the point of the \
             table"
        ),
    )
}

/// Reads a TOML string, or fails naming `context`.
fn string_value(item: &toml_edit::Item, context: &str) -> Result<String> {
    item.as_str().map(ToOwned::to_owned).ok_or_else(|| {
        super::python_stub::unclassifiable(format!(
            "{TABLE}: every annotation must be a string ({context})"
        ))
    })
}

/// Reads a named TOML table.
fn string_table<'a>(item: &'a toml_edit::Item, context: &str) -> Result<&'a toml_edit::Table> {
    item.as_table().ok_or_else(|| {
        super::python_stub::unclassifiable(format!("{TABLE}: `{context}` must be a table"))
    })
}

fn load_string_table(
    entries: &mut BTreeMap<String, String>,
    item: &toml_edit::Item,
    context: &str,
) -> Result<()> {
    let mut parsed = BTreeMap::new();
    for (name, annotation) in string_table(item, context)? {
        parsed.insert(name.to_owned(), string_value(annotation, name)?);
    }
    *entries = parsed;
    Ok(())
}

/// Reads an array of TOML strings from `item[key]`.
fn string_array(item: &toml_edit::Item, context: &str, key: &str) -> Result<Vec<String>> {
    let Some(array) = item.get(key) else {
        return Ok(Vec::new());
    };
    let array = array.as_array().ok_or_else(|| {
        super::python_stub::unclassifiable(format!("{TABLE}: `{context}` must be an array"))
    })?;
    array
        .iter()
        .map(|value| {
            value.as_str().map(ToOwned::to_owned).ok_or_else(|| {
                super::python_stub::unclassifiable(format!(
                    "{TABLE}: `{context}` must hold strings"
                ))
            })
        })
        .collect()
}
