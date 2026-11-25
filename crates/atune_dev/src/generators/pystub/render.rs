//! Rendering: one `.pyi` stub, composed from the live module surface and the
//! annotation table.

use std::fmt::Write as _;

use super::introspection::{Member, MemberKind, ModuleSurface, Param};
use super::python_stub::TABLE;
use super::table::TypeTable;
use crate::error::Result;

/// Collects the annotation text owned by one live module.
fn annotation_source(table: &TypeTable, surface: &ModuleSurface) -> String {
    let prefix = format!("{}.", surface.dotted);
    let mut source = String::new();
    for (dotted, types) in &table.symbols {
        if dotted.starts_with(&prefix) {
            source.push(' ');
            source.push_str(&types.returns);
            for annotation in types.params.values() {
                source.push(' ');
                source.push_str(annotation);
            }
        }
    }
    for member in &surface.members {
        match &member.kind {
            MemberKind::Enum { .. } => source.push_str(" Enum"),
            MemberKind::Constant => {
                let dotted = format!("{}.{}", surface.dotted, member.name);
                if let Some(annotation) = table.constants.get(&dotted) {
                    source.push(' ');
                    source.push_str(annotation);
                }
            }
            _ => {}
        }
    }
    source
}

/// Whether identifier appears as a whole identifier in text.
fn identifier_used(text: &str, identifier: &str) -> bool {
    text.match_indices(identifier).any(|(start, _)| {
        let before = start
            .checked_sub(1)
            .and_then(|index| text.as_bytes().get(index))
            .copied();
        let end = start + identifier.len();
        let after = text.as_bytes().get(end).copied();
        !before.is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
            && !after.is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    })
}

/// Filters one candidate from-import line to names used by a module.
pub(super) fn filtered_import(line: &str, source: &str) -> Option<String> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    let Some((module, names)) = line.split_once(" import ") else {
        let module = line.strip_prefix("import ")?;
        return identifier_used(source, module).then(|| line.to_owned());
    };
    let names: Vec<&str> = names
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty() && identifier_used(source, name))
        .collect();
    (!names.is_empty()).then(|| format!("{module} import {}", names.join(", ")))
}

/// Renders only the candidate imports used by one module.
fn module_imports(table: &TypeTable, surface: &ModuleSurface, prelude: &[String]) -> Vec<String> {
    let mut source = annotation_source(table, surface);
    for line in prelude {
        source.push(' ');
        source.push_str(line);
    }

    let mut imports = Vec::new();
    let mut blank_pending = false;
    for line in &table.imports {
        if line.trim().is_empty() {
            blank_pending = !imports.is_empty();
            continue;
        }
        let Some(line) = filtered_import(line, &source) else {
            continue;
        };
        if blank_pending {
            imports.push(String::new());
        }
        imports.push(line);
        blank_pending = false;
    }
    imports
}

/// Selects type aliases and variables referenced by one module's annotations.
fn module_prelude(table: &TypeTable, surface: &ModuleSurface) -> Vec<String> {
    let mut source = annotation_source(table, surface);
    let mut prelude = Vec::new();
    for line in &table.prelude {
        let Some((name, _)) = line.split_once('=') else {
            continue;
        };
        let name = name.split_once(':').map_or(name, |(name, _)| name).trim();
        if identifier_used(&source, name) {
            prelude.push(line.clone());
            source.push(' ');
            source.push_str(line);
        }
    }
    prelude
}

/// Renders the package's root stub.
#[cfg(test)]
pub(super) fn render(table: &TypeTable, surfaces: &[ModuleSurface]) -> Result<String> {
    render_module(table, surfaces, "atune")
}

/// Renders one of the four generated package stubs.
pub(super) fn render_module(
    table: &TypeTable,
    surfaces: &[ModuleSurface],
    dotted: &str,
) -> Result<String> {
    let surface = module_surface(surfaces, dotted)?;
    let is_package = dotted == "atune";
    let mut out = module_header(table, surface);
    let members = module_members(surface)?;
    render_submodules(&mut out, &members.submodules, is_package);
    render_constants(&mut out, table, surface, &members.constants, is_package)?;
    for member in members.classes {
        out.push_str(&class_block(table, surface.dotted, member)?);
        out.push('\n');
    }
    for member in members.functions {
        let dotted = format!("{}.{}", surface.dotted, member.name);
        out.push_str(&callable_block(table, &dotted, member, 0)?);
        out.push('\n');
    }
    Ok(out)
}

fn module_surface<'a>(surfaces: &'a [ModuleSurface], dotted: &str) -> Result<&'a ModuleSurface> {
    surfaces
        .iter()
        .find(|surface| surface.dotted == dotted)
        .ok_or_else(|| {
            super::python_stub::unclassifiable(format!("no live module surface for `{dotted}`"))
        })
}

fn module_header(table: &TypeTable, surface: &ModuleSurface) -> String {
    let mut out = String::new();
    out.push_str(&banner(surface));
    // The module docstring must be the file's first *statement* or it is only a
    // stray string expression and `atune.__doc__` is not what it says. Comments
    // do not count as statements, so it goes between the banner and the
    // imports.
    if let Some(doc) = &surface.doc {
        out.push_str(&docstring_block(doc, 0));
        out.push('\n');
    }
    let prelude = module_prelude(table, surface);
    let imports = module_imports(table, surface, &prelude);
    for line in &imports {
        out.push_str(line);
        out.push('\n');
    }
    if !imports.is_empty() {
        out.push('\n');
    }
    for line in &prelude {
        out.push_str(line);
        out.push('\n');
    }
    if !prelude.is_empty() {
        out.push('\n');
    }

    out
}

struct ModuleMembers<'a> {
    classes: Vec<&'a Member>,
    functions: Vec<&'a Member>,
    submodules: Vec<&'a Member>,
    constants: Vec<&'a Member>,
}

fn module_members(surface: &ModuleSurface) -> Result<ModuleMembers<'_>> {
    let mut members = ModuleMembers {
        classes: Vec::new(),
        functions: Vec::new(),
        submodules: Vec::new(),
        constants: Vec::new(),
    };
    for member in &surface.members {
        match member.kind {
            MemberKind::Class { .. } | MemberKind::Enum { .. } | MemberKind::Alias { .. } => {
                members.classes.push(member);
            }
            MemberKind::Callable { .. } => members.functions.push(member),
            MemberKind::Submodule => members.submodules.push(member),
            MemberKind::Constant => members.constants.push(member),
            MemberKind::Property => {
                return Err(super::python_stub::unclassifiable(format!(
                    "`{}.{}` is a module-level property, which this generator has no rule for",
                    surface.dotted, member.name
                )));
            }
        }
    }
    // Keep alphabetical order within each group so a one-symbol change remains
    // a one-line diff.
    members
        .classes
        .sort_by(|left, right| left.name.cmp(&right.name));
    members
        .functions
        .sort_by(|left, right| left.name.cmp(&right.name));
    members
        .submodules
        .sort_by(|left, right| left.name.cmp(&right.name));
    members
        .constants
        .sort_by(|left, right| left.name.cmp(&right.name));
    Ok(members)
}

fn render_submodules(out: &mut String, submodules: &[&Member], is_package: bool) {
    if is_package && !submodules.is_empty() {
        // Import sibling stubs before any annotation refers to them. A `.pyi` is
        // not executed, but keeping names available in source order also makes the
        // output valid to tools that inspect annotations as expressions.
        for member in submodules {
            // A package stub imports sibling stubs so annotations such as
            // `samplers.Sampler` resolve to the shipped typed module rather
            // than degrading the runtime module to `ModuleType`.
            let _ = writeln!(out, "from . import {0} as {0}", member.name);
        }
        out.push('\n');
    }
}

fn render_constants(
    out: &mut String,
    table: &TypeTable,
    surface: &ModuleSurface,
    constants: &[&Member],
    is_package: bool,
) -> Result<()> {
    if is_package && !constants.is_empty() {
        // Constants first: `__version__` is a name a reader looks up at the top of a
        // stub, and it is one line.
        for member in constants {
            let dotted = format!("{}.{}", surface.dotted, member.name);
            let annotation = table
                .constants
                .get(&dotted)
                .ok_or_else(|| super::table::missing(&dotted, "constants"))?;
            let _ = writeln!(out, "{}: {annotation}", member.name);
        }
        out.push('\n');
    }
    Ok(())
}

/// The banner every generated stub opens with.
fn banner(surface: &ModuleSurface) -> String {
    format!(
        "# @generated by `cargo dev generate-all --mode write` — do not edit by hand.\n\
         #\n\
         # This stub describes `{}`. Names, defaults and docstrings come from the\n\
         # live module; type annotations come from\n\
         # `crates/atune_dev/pystub_types.toml`. `cargo dev generate-all --mode check`\n\
         # fails on any drift between those sources and this file.\n\
         #\n\
         # Maturin's mixed-package layout ships this file beside the runtime module\n\
         # and `py.typed`.\n\n",
        surface.dotted
    )
}

/// Renders one class.
fn class_block(table: &TypeTable, module: &str, member: &Member) -> Result<String> {
    if let MemberKind::Alias { target } = &member.kind {
        let target = target
            .strip_prefix(module)
            .and_then(|target| target.strip_prefix('.'))
            .unwrap_or(target);
        return Ok(format!("{} = {target}\n", member.name));
    }
    if let MemberKind::Enum { mixin, members } = &member.kind {
        return Ok(enum_block(member, mixin.as_deref(), members));
    }
    let MemberKind::Class { bases, members } = &member.kind else {
        return Err(super::python_stub::unclassifiable(format!(
            "`{}` is not a class",
            member.name
        )));
    };
    class_body(table, module, member, bases, members)
}

fn class_body(
    table: &TypeTable,
    module: &str,
    member: &Member,
    bases: &[String],
    members: &[Member],
) -> Result<String> {
    let mut out = String::new();
    let heading = if bases.is_empty() {
        format!("class {}", member.name)
    } else {
        format!("class {}({})", member.name, bases.join(", "))
    };
    if member.doc.is_none() && members.is_empty() {
        let _ = writeln!(out, "{heading}: ...");
        return Ok(out);
    }
    let _ = writeln!(out, "{heading}:");
    if let Some(doc) = &member.doc {
        out.push_str(&docstring_block(doc, 4));
    }
    if members.is_empty() {
        // A docstring alone is a legal body; nothing else is needed.
        return Ok(out);
    }
    out.push_str(&class_members(table, module, &member.name, members)?);
    Ok(out)
}

fn class_members(
    table: &TypeTable,
    module: &str,
    class_name: &str,
    members: &[Member],
) -> Result<String> {
    let mut out = String::new();
    for nested in members {
        out.push('\n');
        let dotted = format!("{module}.{class_name}.{}", nested.name);
        match nested.kind {
            MemberKind::Property => out.push_str(&property_block(table, &dotted, nested)?),
            MemberKind::Callable { .. } => {
                out.push_str(&callable_block(table, &dotted, nested, 4)?);
            }
            MemberKind::Class { .. }
            | MemberKind::Enum { .. }
            | MemberKind::Alias { .. }
            | MemberKind::Submodule
            | MemberKind::Constant => {
                return Err(super::python_stub::unclassifiable(format!(
                    "`{dotted}` is a nested class, enum, module or constant, which this generator \
                     has no rule for"
                )));
            }
        }
    }
    Ok(out)
}

/// Renders one `enum.Enum` subclass and its members.
///
/// The members carry their values, because for a `str` enum the value *is* the
/// API — `atune.TrialState.COMPLETE == "complete"` is the property the class
/// exists for, and a stub that wrote `COMPLETE: str` would hide it.
fn enum_block(member: &Member, mixin: Option<&str>, members: &[(String, String)]) -> String {
    let bases = match mixin {
        Some(mixin) => format!("{mixin}, Enum"),
        None => "Enum".to_owned(),
    };
    let mut out = String::new();
    let _ = writeln!(out, "class {}({bases}):", member.name);
    if let Some(doc) = &member.doc {
        out.push_str(&docstring_block(doc, 4));
        out.push('\n');
    }
    for (name, value) in members {
        let _ = writeln!(out, "    {name} = {value}");
    }
    out
}

/// Renders one `@property`.
fn property_block(table: &TypeTable, dotted: &str, member: &Member) -> Result<String> {
    let types = table
        .symbols
        .get(dotted)
        .ok_or_else(|| super::table::missing(dotted, "symbols"))?;
    if !types.params.is_empty() {
        return Err(super::python_stub::unclassifiable(format!(
            "{TABLE}: `symbols.\"{dotted}\"` is a property and must have no `params`"
        )));
    }
    let mut out = String::new();
    let _ = writeln!(out, "    @property");
    let _ = writeln!(out, "    def {}(self) -> {}:", member.name, types.returns);
    match &member.doc {
        Some(doc) => out.push_str(&docstring_block(doc, 8)),
        None => {
            let _ = writeln!(out, "        ...");
        }
    }
    Ok(out)
}

/// Renders one function or method.
pub(super) fn callable_block(
    table: &TypeTable,
    dotted: &str,
    member: &Member,
    indent: usize,
) -> Result<String> {
    let MemberKind::Callable {
        params,
        is_method,
        is_class_method,
    } = &member.kind
    else {
        return Err(super::python_stub::unclassifiable(format!(
            "`{dotted}` is not a callable"
        )));
    };
    let types = table
        .symbols
        .get(dotted)
        .ok_or_else(|| super::table::missing(dotted, "symbols"))?;

    let rendered = callable_parameters(types, dotted, params, *is_method, *is_class_method)?;
    let pad = " ".repeat(indent);
    let mut out = String::new();
    if *is_class_method {
        let _ = writeln!(out, "{pad}@classmethod");
    }
    let signature = format!(
        "{pad}def {}({}) -> {}:",
        member.name,
        rendered.join(", "),
        types.returns
    );
    match &member.doc {
        Some(doc) => {
            let _ = writeln!(out, "{signature}");
            out.push_str(&docstring_block(doc, indent + 4));
        }
        None => {
            let _ = writeln!(out, "{signature} ...");
        }
    }
    Ok(out)
}

fn callable_parameters(
    types: &super::table::SymbolTypes,
    dotted: &str,
    params: &[Param],
    is_method: bool,
    is_class_method: bool,
) -> Result<Vec<String>> {
    let mut rendered: Vec<String> = Vec::with_capacity(params.len() + 1);
    if is_method {
        rendered.push(if is_class_method { "cls" } else { "self" }.to_owned());
    }
    let mut star_written = false;
    for param in params {
        callable_parameter(types, dotted, param, &mut star_written, &mut rendered)?;
    }
    check_parameter_names(types, dotted, params)?;
    Ok(rendered)
}

fn callable_parameter(
    types: &super::table::SymbolTypes,
    dotted: &str,
    param: &Param,
    star_written: &mut bool,
    rendered: &mut Vec<String>,
) -> Result<()> {
    if param.keyword_only && !*star_written {
        rendered.push("*".to_owned());
        *star_written = true;
    }
    let annotation = types.params.get(&param.name).ok_or_else(|| {
        super::python_stub::unclassifiable(format!(
            "`{dotted}` takes `{}`, which has no annotation.\nhint: add it to {TABLE}:\n\
             hint:   [symbols.\"{dotted}\"]\n\
             hint:   params = {{ {} = \"…\" }}",
            param.name, param.name
        ))
    })?;
    rendered.push(match &param.default {
        Some(default) => format!("{}: {annotation} = {default}", param.name),
        None => format!("{}: {annotation}", param.name),
    });
    Ok(())
}

fn check_parameter_names(
    types: &super::table::SymbolTypes,
    dotted: &str,
    params: &[Param],
) -> Result<()> {
    for name in types.params.keys() {
        if !params.iter().any(|param| &param.name == name) {
            return Err(super::python_stub::unclassifiable(format!(
                "{TABLE}: `symbols.\"{dotted}\".params` annotates `{name}`, which the binding does \
                 not take"
            )));
        }
    }
    Ok(())
}

/// Renders a docstring at `indent` columns.
///
/// Backslashes and embedded `"""` are escaped, so any `///` comment — a LaTeX
/// fragment included — round-trips into a legal Python string literal.
pub(super) fn docstring_block(doc: &str, indent: usize) -> String {
    let pad = " ".repeat(indent);
    let escaped = doc.replace('\\', "\\\\").replace("\"\"\"", "\\\"\\\"\\\"");
    let mut out = String::new();
    let mut lines = escaped.lines();
    let first = lines.next().unwrap_or_default();
    let rest: Vec<&str> = lines.collect();
    if rest.is_empty() {
        let _ = writeln!(out, "{pad}\"\"\"{first}\"\"\"");
        return out;
    }
    let _ = writeln!(out, "{pad}\"\"\"{first}");
    for line in rest {
        if line.trim().is_empty() {
            out.push('\n');
        } else {
            let _ = writeln!(out, "{pad}{line}");
        }
    }
    let _ = writeln!(out, "{pad}\"\"\"");
    out
}

#[cfg(test)]
mod tests {
    use super::{Member, MemberKind, ModuleSurface, Param, callable_parameters, render_module};
    use crate::generators::pystub::introspection::introspect;
    use crate::generators::pystub::table::{SymbolTypes, TypeTable};

    #[test]
    fn callable_render_preserves_keyword_only_boundary() {
        let dotted = "atune.example";
        let params = vec![
            Param {
                name: "value".to_owned(),
                default: None,
                keyword_only: false,
            },
            Param {
                name: "label".to_owned(),
                default: None,
                keyword_only: true,
            },
            Param {
                name: "enabled".to_owned(),
                default: Some("False".to_owned()),
                keyword_only: true,
            },
        ];
        let mut table = TypeTable::default();
        table.symbols.insert(
            format!("{dotted}.inspect"),
            SymbolTypes {
                returns: "None".to_owned(),
                params: [
                    ("value".to_owned(), "int".to_owned()),
                    ("label".to_owned(), "str".to_owned()),
                    ("enabled".to_owned(), "bool".to_owned()),
                ]
                .into(),
            },
        );
        let surfaces = [ModuleSurface {
            dotted,
            doc: None,
            members: vec![Member {
                name: "inspect".to_owned(),
                doc: None,
                live_type_identity: None,
                kind: MemberKind::Callable {
                    params,
                    is_method: false,
                    is_class_method: false,
                },
            }],
        }];

        let stub = render_module(&table, &surfaces, dotted).unwrap();

        assert!(
            stub.lines().any(|line| {
                line == "def inspect(value: int, *, label: str, enabled: bool = False) -> None: ..."
            }),
            "{stub}"
        );
    }

    #[test]
    fn grid_signature_reserves_a_receiver_slot() {
        let surfaces = introspect().expect("embedded API introspects");
        let samplers = surfaces
            .iter()
            .find(|surface| surface.dotted == "atune.samplers")
            .expect("sampler module is present");
        let grid = samplers
            .members
            .iter()
            .find(|member| member.name == "Grid")
            .expect("Grid factory is present");
        let MemberKind::Callable {
            params,
            is_method,
            is_class_method,
        } = &grid.kind
        else {
            panic!("Grid is a callable factory");
        };

        assert_eq!(params.len(), 1);
        assert_eq!(params[0].name, "search_space");
        assert!(!is_method);
        assert!(!is_class_method);

        let table = TypeTable::load().expect("pystub type table loads");
        let types = table
            .symbols
            .get("atune.samplers.Grid")
            .expect("Grid annotations are present");
        let rendered = callable_parameters(
            types,
            "atune.samplers.Grid",
            params,
            *is_method,
            *is_class_method,
        )
        .expect("Grid signature renders");

        assert_eq!(
            rendered,
            ["search_space: dict[str, Sequence[Any]]".to_owned()]
        );
        // One positional parameter plus one receiver slot gives capacity two.
        assert_eq!(rendered.capacity(), 2);
    }
}
