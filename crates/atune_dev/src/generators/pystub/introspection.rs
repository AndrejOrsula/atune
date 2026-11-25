//! Introspection of the live embedded Python package.

use super::python_stub::{GENERATOR, MODULES, SKIPPED_DUNDERS};
use crate::error::Result;
use crate::markdown;
use pyo3::prelude::{Bound, PyAny, PyAnyMethods, PyDictMethods, PyResult, Python};
use pyo3::types::{PyDict, PyIterator, PyModule, PyString, PyType};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fmt::Write as _;
use std::mem;

// ---------------------------------------------------------------------------
// The live module
// ---------------------------------------------------------------------------

/// One module's public surface, as the live interpreter reports it.
///
/// Visible to the sibling `api_links` generator, which needs the same symbol set
/// for the Python half of its map and reads it from the same live module rather
/// than from a second, wheel-shaped source.
#[derive(Debug)]
pub(in crate::generators) struct ModuleSurface {
    /// The dotted module name.
    pub(in crate::generators) dotted: &'static str,
    /// The module's own docstring, if it has one.
    pub(super) doc: Option<String>,
    /// Its members, in `__all__` order.
    pub(in crate::generators) members: Vec<Member>,
}

/// One member of a module or class.
#[derive(Debug)]
pub(in crate::generators) struct Member {
    /// The attribute name.
    pub(in crate::generators) name: String,
    /// Its docstring, if any.
    pub(super) doc: Option<String>,
    /// The identity of a live Python class object, when this member is one.
    ///
    /// The pointer is used only while the embedded interpreter is attached: it
    /// is Python's object identity, not a value that is rendered or persisted.
    pub(super) live_type_identity: Option<usize>,
    /// What kind of thing it is.
    pub(in crate::generators) kind: MemberKind,
}

/// The shapes a member can take.
#[derive(Debug)]
pub(in crate::generators) enum MemberKind {
    /// A nested module (`atune.samplers`).
    Submodule,
    /// A class, with the members the stub must describe.
    Class {
        /// Base classes other than `object`, by name.
        bases: Vec<String>,
        /// Methods and properties.
        members: Vec<Member>,
    },
    /// An `enum.Enum` subclass (`atune.TrialState`), with its mixin type and its
    /// members' names and values.
    ///
    /// Kept apart from [`MemberKind::Class`] because an enum class's `__dict__`
    /// is full of the machinery `enum` puts there (`_member_map_`,
    /// `_value2member_map_`, `_generate_next_value_`, …), none of which is API,
    /// and because what a stub has to say about one is its *members*, not its
    /// methods.
    Enum {
        /// The mixin type's name (`str`), or `None` for a plain `Enum`.
        mixin: Option<String>,
        /// `(name, repr-of-value)` per member, in declaration order.
        members: Vec<(String, String)>,
    },
    /// A second public name for a canonical live class, with its fully-qualified
    /// target path.
    Alias {
        /// The canonical class path selected from all names for this object.
        target: String,
    },
    /// A module-level constant (`atune.__version__`).
    Constant,
    // The three variants below are read by name in this module only; the
    // `api_links` generator matches on `Class` and ignores the rest.
    /// A function or method, with its parsed `__text_signature__`.
    Callable {
        /// The parameters, excluding the instance or class receiver.
        params: Vec<Param>,
        /// Whether the callable binds an instance receiver.
        is_method: bool,
        /// Whether the callable binds a class receiver.
        is_class_method: bool,
    },
    /// A getter (`#[getter]` or `#[pyo3(get)]`).
    Property,
}

/// One parameter of a callable.
///
/// `pub(super)` only because [`MemberKind::Callable`] names it and that variant is
/// visible to the sibling `api_links` generator; its fields stay private, because
/// nothing outside this module reads a signature.
#[derive(Debug)]
pub(in crate::generators) struct Param {
    /// Its name.
    pub(super) name: String,
    /// Its default, as pyo3 rendered it, if it has one.
    pub(super) default: Option<String>,
    /// Whether a bare `*` preceded it.
    pub(super) keyword_only: bool,
}

/// Reads the four native surfaces and the inline-typed Python adapter.
///
/// # Errors
///
/// [`crate::error::Error::Unclassifiable`] for anything the embedded interpreter cannot be made
/// to describe: a module that will not import, a missing `__all__`, a callable
/// with no `__text_signature__`, a special method there is no rule for.
pub(in crate::generators) fn introspect() -> Result<Vec<ModuleSurface>> {
    atune_python::init_python();
    Python::attach(|py| {
        let mut surfaces: Vec<ModuleSurface> = MODULES
            .iter()
            .map(|dotted| module_surface(py, dotted))
            .collect::<Result<_>>()?;
        // Pure Python owns its inline annotations, not a fifth hand-written
        // stub. Load the shipped source beside the embedded native API so its
        // exports still get annotation coverage and generated API links without a
        // wheel or the optional Optuna dependency. The `atune.optuna` package
        // also carries an Optuna-compatible facade, whose surface is
        // Optuna's own API rather than atune's; the generator covers only the
        // self-contained adapter module, loaded under the package's name.
        let source = CString::new(include_str!(
            "../../../../atune_py/python/atune/optuna/_adapter.py"
        ))
        .map_err(|error| {
            super::python_stub::unclassifiable(format!("adapter source contains NUL: {error}"))
        })?;
        PyModule::from_code(py, &source, c"atune/optuna/_adapter.py", c"atune.optuna").map_err(
            |error| {
                super::python_stub::unclassifiable(format!("cannot load adapter source: {error}"))
            },
        )?;
        surfaces.push(module_surface(py, "atune.optuna")?);
        canonicalize_aliases(&mut surfaces);
        Ok(surfaces)
    })
}

/// Reads one module's surface.
fn module_surface(py: Python<'_>, dotted: &'static str) -> Result<ModuleSurface> {
    let module = py.import(dotted).map_err(|error| {
        super::python_stub::unclassifiable(format!(
            "cannot import `{dotted}` from the embedded interpreter: {error}"
        ))
    })?;
    let names: Vec<String> = module
        .getattr("__all__")
        .and_then(|all| all.extract())
        .map_err(|error| {
            super::python_stub::unclassifiable(format!(
                "`{dotted}` has no readable `__all__`: {error}\nhint: pyo3 builds `__all__` from \
                 the `add_class`/`add_function`/`add` calls in `crates/atune_py/src/lib.rs`; if a \
                 pyo3 upgrade stopped doing that, this generator has lost its symbol registry"
            ))
        })?;

    let mut members = Vec::with_capacity(names.len());
    for name in names {
        members.push(module_member(&module, dotted, name)?);
    }
    Ok(ModuleSurface {
        dotted,
        doc: docstring(module.as_any())?,
        members,
    })
}

fn module_member(module: &Bound<'_, PyModule>, dotted: &str, name: String) -> Result<Member> {
    let value = module.getattr(name.as_str()).map_err(|error| {
        super::python_stub::unclassifiable(format!(
            "`{dotted}.{name}` is in `__all__` but absent: {error}"
        ))
    })?;
    let doc = docstring(&value)?;
    let live_type_identity = value
        .is_instance_of::<PyType>()
        .then(|| value.as_ptr() as usize);
    let kind = module_member_kind(&value, dotted, &name)?;
    Ok(Member {
        name,
        doc,
        live_type_identity,
        kind,
    })
}

fn module_member_kind(value: &Bound<'_, PyAny>, dotted: &str, name: &str) -> Result<MemberKind> {
    if value.is_instance_of::<PyModule>() {
        Ok(MemberKind::Submodule)
    } else if value.is_instance_of::<PyType>() {
        if is_enum_class(value) {
            enum_kind(value, &format!("{dotted}.{name}"))
        } else {
            class_kind(value, &format!("{dotted}.{name}"))
        }
    } else if value.is_instance_of::<PyString>() {
        // A module-level constant. `__version__` is the only one today, and
        // the annotation still comes from the table — the value is *not*
        // rendered into the stub, because a stub that pins the version would
        // have to be regenerated on every release bump.
        Ok(MemberKind::Constant)
    } else {
        callable_kind(value, &format!("{dotted}.{name}"))
    }
}

/// Replaces duplicate public names for one live Python class with aliases.
///
/// The canonical name is the lexicographically smallest fully-qualified export
/// path, so the result does not depend on module or `__all__` iteration order.
fn canonicalize_aliases(surfaces: &mut [ModuleSurface]) {
    let mut occurrences: BTreeMap<usize, Vec<(String, usize, usize)>> = BTreeMap::new();
    for (surface_index, surface) in surfaces.iter().enumerate() {
        for (member_index, member) in surface.members.iter().enumerate() {
            let Some(identity) = member.live_type_identity else {
                continue;
            };
            occurrences.entry(identity).or_default().push((
                format!("{}.{}", surface.dotted, member.name),
                surface_index,
                member_index,
            ));
        }
    }

    for names in occurrences.values_mut() {
        if names.len() < 2 {
            continue;
        }
        names.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        let canonical = names[0].0.clone();
        for (_, surface_index, member_index) in names.iter().skip(1) {
            surfaces[*surface_index].members[*member_index].kind = MemberKind::Alias {
                target: canonical.clone(),
            };
        }
    }
}

/// Whether `value` is a subclass of `enum.Enum`.
///
/// Answered by walking `__mro__` rather than by importing `enum` and calling
/// `issubclass`, so the check cannot fail in a way that silently reports "not an
/// enum" and sends the class down the ordinary-class path, where it would die on
/// `_member_map_`.
fn is_enum_class(value: &Bound<'_, PyAny>) -> bool {
    let Ok(mro) = value.getattr("__mro__") else {
        return false;
    };
    let Ok(entries) = mro.extract::<Vec<Bound<'_, PyAny>>>() else {
        return false;
    };
    entries.iter().any(|base| {
        base.getattr("__module__")
            .and_then(|module| module.extract::<String>())
            .is_ok_and(|module| module == "enum")
            && base
                .getattr("__name__")
                .and_then(|name| name.extract::<String>())
                .is_ok_and(|name| name == "Enum")
    })
}

/// Reads an enum class's mixin type and its members.
///
/// The values are rendered with Python's `repr`, which is what a stub writes for
/// a literal default anywhere else in this file, and [`literal`] then refuses
/// anything that is not a plain literal — so an enum over some non-literal value
/// stops the run instead of putting an address in a committed file.
fn enum_kind(value: &Bound<'_, PyAny>, dotted: &str) -> Result<MemberKind> {
    let mixin = value
        .getattr("_member_type_")
        .ok()
        .and_then(|member_type| {
            member_type
                .getattr("__name__")
                .and_then(|name| name.extract::<String>())
                .ok()
        })
        .filter(|name| name != "object");

    let names: Vec<String> = value
        .getattr("_member_names_")
        .and_then(|names| names.extract())
        .map_err(|error| {
            super::python_stub::unclassifiable(format!(
                "`{dotted}` is an enum with no readable `_member_names_`: {error}"
            ))
        })?;
    if names.is_empty() {
        return Err(super::python_stub::unclassifiable(format!(
            "`{dotted}` is an enum with no members, which a stub cannot describe"
        )));
    }

    let mut members = Vec::with_capacity(names.len());
    for name in names {
        let rendered = value
            .getattr(name.as_str())
            .and_then(|member| member.getattr("value"))
            .and_then(|value| value.repr())
            .and_then(|repr| repr.extract::<String>())
            .map_err(|error| {
                super::python_stub::unclassifiable(format!(
                    "`{dotted}.{name}` has no readable value: {error}"
                ))
            })?;
        members.push((name, literal(&rendered, dotted)?));
    }
    Ok(MemberKind::Enum { mixin, members })
}

/// Reads a class's bases and members.
fn class_kind(value: &Bound<'_, PyAny>, dotted: &str) -> Result<MemberKind> {
    let bases = class_bases(value, dotted)?;
    let own = class_attributes(value, dotted)?;

    let mut members = Vec::new();
    for (name, attribute) in own {
        if let Some(member) = class_member(value, dotted, name, &attribute)? {
            members.push(member);
        }
    }
    members.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(MemberKind::Class { bases, members })
}

fn class_bases(value: &Bound<'_, PyAny>, dotted: &str) -> Result<Vec<String>> {
    Ok(value
        .getattr("__bases__")
        .and_then(|bases| bases.extract::<Vec<Bound<'_, PyAny>>>())
        .map_err(|error| {
            super::python_stub::unclassifiable(format!(
                "`{dotted}` has no readable `__bases__`: {error}"
            ))
        })?
        .iter()
        .map(|base| {
            base.getattr("__name__")
                .and_then(|name| name.extract::<String>())
                .map_err(|error| {
                    super::python_stub::unclassifiable(format!(
                        "a base class of `{dotted}` has no name: {error}"
                    ))
                })
        })
        .collect::<Result<Vec<String>>>()?
        .into_iter()
        .filter(|name| name != "object")
        .collect())
}

fn class_attributes<'py>(
    value: &Bound<'py, PyAny>,
    dotted: &str,
) -> Result<Vec<(String, Bound<'py, PyAny>)>> {
    // A type's `__dict__` is a `mappingproxy`, not a `dict`, so it cannot be
    // extracted as one; `.items()` gives the same pairs and keeps the pyo3
    // declaration order (which the sort below makes irrelevant anyway).
    let own = value
        .getattr("__dict__")
        .and_then(|dict| dict.call_method0("items"))
        .and_then(|items| {
            items
                .try_iter()?
                .map(|pair| pair.and_then(|pair| pair.extract::<(String, Bound<'_, PyAny>)>()))
                .collect::<PyResult<Vec<_>>>()
        })
        .map_err(|error| {
            super::python_stub::unclassifiable(format!(
                "`{dotted}` has no readable `__dict__`: {error}"
            ))
        })?;
    Ok(own)
}

fn class_member(
    value: &Bound<'_, PyAny>,
    dotted: &str,
    name: String,
    attribute: &Bound<'_, PyAny>,
) -> Result<Option<Member>> {
    // PyO3 places a #[new] signature on the class itself. Its __new__
    // slot is generic (*args, **kwargs), so render the class signature as
    // a typed __init__ instead. Other special methods still fail closed.
    if name == "__new__" {
        let constructor_path = format!("{dotted}.__init__");
        let MemberKind::Callable { params, .. } = callable_kind(value, &constructor_path)? else {
            return Err(super::python_stub::unclassifiable(format!(
                "`{dotted}` has no constructor signature"
            )));
        };
        return Ok(Some(Member {
            name: "__init__".to_owned(),
            doc: None,
            live_type_identity: None,
            kind: MemberKind::Callable {
                params,
                is_method: true,
                is_class_method: false,
            },
        }));
    }
    if name.starts_with("__") && name.ends_with("__") {
        if SKIPPED_DUNDERS.contains(&name.as_str()) {
            return Ok(None);
        }
        return Err(super::python_stub::unclassifiable(format!(
            "`{dotted}.{name}` is a special method this generator has no rule for.\nhint: a \
                 new `__len__` or operator on a `#[pyclass]` is public API and must be \
                 typed; add it to `SKIPPED_DUNDERS` in \
                `crates/atune_dev/src/generators/pystub/python_stub.rs` only if the stub genuinely need not \
                 describe it"
        )));
    }
    let member_path = format!("{dotted}.{name}");
    let doc = docstring(attribute)?;
    let kind = class_attribute_kind(attribute, &member_path)?;
    Ok(Some(Member {
        name,
        doc,
        live_type_identity: None,
        kind,
    }))
}

fn class_attribute_kind(attribute: &Bound<'_, PyAny>, member_path: &str) -> Result<MemberKind> {
    if attribute.hasattr("__text_signature__").unwrap_or(false)
        && !attribute
            .getattr("__text_signature__")
            .is_ok_and(|s| s.is_none())
    {
        callable_kind(attribute, member_path)
    } else if is_descriptor(attribute) {
        Ok(MemberKind::Property)
    } else {
        Err(super::python_stub::unclassifiable(format!(
            "`{member_path}` is neither a callable nor a getter, and this generator has no \
             rule for it"
        )))
    }
}

/// Whether `value` is one of the descriptor types pyo3 produces for a getter.
fn is_descriptor(value: &Bound<'_, PyAny>) -> bool {
    let Ok(kind) = value.get_type().getattr("__name__") else {
        return false;
    };
    let Ok(kind) = kind.extract::<String>() else {
        return false;
    };
    matches!(
        kind.as_str(),
        "getset_descriptor" | "member_descriptor" | "property"
    )
}

/// Reads a callable's `__text_signature__`.
fn callable_kind(value: &Bound<'_, PyAny>, dotted: &str) -> Result<MemberKind> {
    let signature: String = if dotted.starts_with("atune.optuna.") {
        optuna_signature(value, dotted)?
    } else {
        value
            .getattr("__text_signature__")
            .and_then(|signature| signature.extract())
            .map_err(|error| {
                super::python_stub::unclassifiable(format!(
                    "`{dotted}` has no `__text_signature__`: {error}\nhint: pyo3 derives it from the \
                     `#[pyo3(signature = …)]` attribute and from the Rust argument names; a callable \
                     without one cannot be described"
                ))
            })?
    };
    let (params, is_method, is_class_method) = parse_signature(&signature, dotted)?;
    Ok(MemberKind::Callable {
        params,
        is_method,
        is_class_method,
    })
}

fn optuna_signature(value: &Bound<'_, PyAny>, dotted: &str) -> Result<String> {
    // inspect.signature reads source functions. Remove annotations before
    // feeding the existing parameter parser; the type table still checks
    // every exported name and parameter, fail-closed in both directions.
    let inspect = value.py().import("inspect").map_err(|error| {
        super::python_stub::unclassifiable(format!("cannot inspect `{dotted}`: {error}"))
    })?;
    ensure_python_function(&inspect, value, dotted)?;
    let signature = inspect
        .call_method1("signature", (value,))
        .map_err(|error| {
            super::python_stub::unclassifiable(format!("cannot read `{dotted}` signature: {error}"))
        })?;
    let parameters = signature
        .getattr("parameters")
        .and_then(|params| params.call_method0("values"))
        .and_then(|params| params.try_iter())
        .map_err(|error| {
            super::python_stub::unclassifiable(format!(
                "cannot read `{dotted}` parameters: {error}"
            ))
        })?;
    let empty = inspect
        .getattr("Parameter")
        .and_then(|kind| kind.getattr("empty"))
        .map_err(|error| {
            super::python_stub::unclassifiable(format!("cannot inspect annotations: {error}"))
        })?;
    let parts = optuna_parameter_parts(value, parameters, &empty)?;
    Ok(format!("({})", parts.join(", ")))
}

fn ensure_python_function(
    inspect: &Bound<'_, PyModule>,
    value: &Bound<'_, PyAny>,
    dotted: &str,
) -> Result<()> {
    let function = inspect
        .call_method1("isfunction", (value,))
        .and_then(|result| result.extract::<bool>())
        .map_err(|error| {
            super::python_stub::unclassifiable(format!("cannot inspect `{dotted}`: {error}"))
        })?;
    if !function {
        return Err(super::python_stub::unclassifiable(format!(
            "`{dotted}` is not a Python function"
        )));
    }
    Ok(())
}

fn optuna_parameter_parts(
    value: &Bound<'_, PyAny>,
    parameters: Bound<'_, PyIterator>,
    empty: &Bound<'_, PyAny>,
) -> Result<Vec<String>> {
    let mut parts = Vec::new();
    for param in parameters {
        let param = param.map_err(|error| super::python_stub::unclassifiable(error.to_string()))?;
        let kwargs = PyDict::new(value.py());
        kwargs
            .set_item("annotation", empty)
            .map_err(|error| super::python_stub::unclassifiable(error.to_string()))?;
        parts.push(
            param
                .call_method("replace", (), Some(&kwargs))
                .and_then(|param| param.str())
                .and_then(|param| param.extract::<String>())
                .map_err(|error| super::python_stub::unclassifiable(error.to_string()))?,
        );
    }
    Ok(parts)
}

/// Parses instance and class method signatures into parameters and receiver kind.
pub(super) fn parse_signature(signature: &str, dotted: &str) -> Result<(Vec<Param>, bool, bool)> {
    let inner = signature
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
        .ok_or_else(|| {
            super::python_stub::unclassifiable(format!(
                "`{dotted}`'s __text_signature__ is not parenthesised: {signature}"
            ))
        })?;

    let mut parsed = ParsedSignature::default();
    for (index, token) in split_top_level(inner).into_iter().enumerate() {
        parse_signature_token(&mut parsed, token.trim(), index, signature, dotted)?;
    }
    Ok((parsed.params, parsed.is_method, parsed.is_class_method))
}

#[derive(Default)]
struct ParsedSignature {
    params: Vec<Param>,
    is_method: bool,
    is_class_method: bool,
    keyword_only: bool,
}

fn parse_signature_token(
    parsed: &mut ParsedSignature,
    token: &str,
    index: usize,
    signature: &str,
    dotted: &str,
) -> Result<()> {
    if token.is_empty() {
        return Ok(());
    }
    if handle_receiver(parsed, token, index, signature, dotted)? {
        return Ok(());
    }
    if parse_keyword_marker(parsed, token) {
        return Ok(());
    }
    if token.starts_with('*') {
        return Err(super::python_stub::unclassifiable(format!(
            "`{dotted}` takes `{token}`, and this generator has no rule for a variadic \
             parameter: {signature}"
        )));
    }
    let (name, default) = match token.split_once('=') {
        Some((name, default)) => (name.trim(), Some(literal(default.trim(), dotted)?)),
        None => (token, None),
    };
    parsed.params.push(Param {
        name: name.to_owned(),
        default,
        keyword_only: parsed.keyword_only,
    });
    Ok(())
}

fn handle_receiver(
    parsed: &mut ParsedSignature,
    token: &str,
    index: usize,
    signature: &str,
    dotted: &str,
) -> Result<bool> {
    if token == "$self" || token == "$cls" {
        if index != 0 {
            return Err(super::python_stub::unclassifiable(format!(
                "`{dotted}`'s __text_signature__ has `{token}` in position {index}: {signature}"
            )));
        }
        parsed.is_method = true;
        parsed.is_class_method = token == "$cls";
        return Ok(true);
    }
    Ok(false)
}

fn parse_keyword_marker(parsed: &mut ParsedSignature, token: &str) -> bool {
    if token == "/" {
        return true;
    }
    if token == "*" {
        parsed.keyword_only = true;
        return true;
    }
    false
}

/// Accepts a default only if it is a plain Python literal or the stub placeholder.
///
/// `...` is accepted when `PyO3` renders an opaque Rust-expression default; the
/// committed stub can then use Python's standard placeholder without copying a
/// Rust constant. Other non-literals (including an address-bearing object repr)
/// fail closed because they would make generated output unreproducible.
pub(super) fn literal(default: &str, dotted: &str) -> Result<String> {
    // `...` is PyO3's rendering for a Rust-expression default. In a stub it is
    // the standard placeholder for an opaque runtime default, so constants
    // sourced from the core can remain authoritative without copying their
    // values into the binding or the stub generator input.
    if is_plain_literal(default, dotted) {
        return Ok(default.to_owned());
    }
    Err(super::python_stub::unclassifiable(format!(
        "`{dotted}` has the default `{default}`, which is not a plain Python literal; a stub \
         cannot reproduce it and an address or an expression in a committed file would not be \
         reproducible"
    )))
}

fn is_plain_literal(default: &str, dotted: &str) -> bool {
    matches!(default, "None" | "True" | "False" | "...")
        || tuple_literal(default, dotted)
        || quoted_literal(default, '"')
        || quoted_literal(default, '\'')
        || numeric_literal(default)
}

fn tuple_literal(default: &str, dotted: &str) -> bool {
    if !default.starts_with('(') || !default.ends_with(')') {
        return false;
    }
    let entries = split_top_level(&default[1..default.len() - 1]);
    entries.iter().enumerate().all(|(index, entry)| {
        let entry = entry.trim();
        if entry.is_empty() {
            index == entries.len() - 1
        } else {
            literal(entry, dotted).is_ok()
        }
    })
}

fn quoted_literal(default: &str, quote: char) -> bool {
    default.starts_with(quote) && default.ends_with(quote) && default.len() >= 2
}

fn numeric_literal(default: &str) -> bool {
    default
        .strip_prefix('-')
        .unwrap_or(default)
        .chars()
        .all(|character| character.is_ascii_digit() || character == '.')
        && default.chars().any(|character| character.is_ascii_digit())
}

/// Splits on commas that are not inside a bracket or a quote.
pub(super) fn split_top_level(input: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0_usize;
    let mut quote: Option<char> = None;
    let mut current = String::new();
    for character in input.chars() {
        match (quote, character) {
            (Some(open), _) if character == open => {
                quote = None;
                current.push(character);
            }
            (None, '"' | '\'') => {
                quote = Some(character);
                current.push(character);
            }
            (None, '(' | '[' | '{') => {
                depth += 1;
                current.push(character);
            }
            (None, ')' | ']' | '}') => {
                depth = depth.saturating_sub(1);
                current.push(character);
            }
            (None, ',') if depth == 0 => {
                parts.push(mem::take(&mut current));
            }
            // Everything else is a literal character: an ordinary one outside a
            // quote, or any character inside one. The arms above that could also
            // match a quoted character all require `quote` to be `None`, so
            // falling through to here is the in-quote path too.
            _ => current.push(character),
        }
    }
    parts.push(current);
    parts
}

/// Puts the label of `[label](rust::path)` into a code span.
///
/// `markdown::strip_intra_doc_links` understands rustdoc's `` [`Item`](path) ``
/// spelling and **fails closed** on any other label, which is right for the
/// three Markdown generators: their prose is a handful of maintainer-written
/// comments, and stopping the run is how a bad link gets fixed. `pystub` is
/// different in kind — its input is every doc comment in `crates/atune_py/src`
/// verbatim, and `crates/atune_py/src/study.rs` uses the plain-label spelling
/// (`[pruned](atune_facade::trial::TrialState::Pruned)`), a file this generator
/// does not own. Refusing to translate a legal rustdoc link would not be
/// fail-closed, it would be stuck.
///
/// So this normalises the label into a code span and hands the result to the
/// shared rewrite, which then applies its own rules unchanged — including its
/// refusal of anything it still cannot classify. Only a target carrying `::` is
/// touched, so an ordinary relative link is never disturbed.
pub(super) fn code_span_labels(doc: &str) -> String {
    let mut out = String::with_capacity(doc.len());
    let mut rest = doc;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let parsed = after.find("](").and_then(|close| {
            let tail = &after[close + 2..];
            tail.find(')').map(|end| (&after[..close], &tail[..end]))
        });
        match parsed {
            Some((label, target))
                if target.contains("::")
                    && !target.contains('/')
                    && !label.contains('`')
                    && !label.contains('[') =>
            {
                let _ = write!(out, "[`{label}`]({target})");
                rest = &after[label.len() + target.len() + 3..];
            }
            _ => {
                out.push('[');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Reads `__doc__`, treating an empty string as absent.
fn docstring(value: &Bound<'_, PyAny>) -> Result<Option<String>> {
    let Ok(doc) = value.getattr("__doc__") else {
        return Ok(None);
    };
    if doc.is_none() {
        return Ok(None);
    }
    let doc: String = doc.extract().map_err(|error| {
        super::python_stub::unclassifiable(format!("a `__doc__` is not a string: {error}"))
    })?;
    // `crates/atune_py/src/**` is Rust, so pyo3 copies rustdoc's intra-doc link
    // syntax — `[`optimize_with`](atune_facade::Study::optimize_with)`, and the
    // shortcut `[`ReevalEntry`]` — straight into `__doc__`. Published as-is
    // those become relative links to pages that do not exist, and
    // `mkdocs build --strict` rejects them (measured: four warnings, all from
    // this). `markdown::strip_intra_doc_links` is the same fail-closed rewrite
    // the three Markdown generators use, so all four treat a doc comment the
    // same way.
    let doc = markdown::strip_intra_doc_links(GENERATOR, &code_span_labels(doc.trim_end()))?;
    Ok((!doc.is_empty()).then_some(doc))
}

#[cfg(test)]
mod tests {
    use super::{MemberKind, class_member};
    use pyo3::prelude::{PyAnyMethods, Python};
    use pyo3::types::PyModule;
    use std::ffi::CString;

    #[test]
    fn near_dunder_property_names_are_not_special_methods() {
        atune_python::init_python();
        Python::attach(|py| {
            let builtins = py.import("builtins")?;
            let owner = builtins.getattr("object")?.call0()?;
            let getter = py.eval(c"lambda self: 1", None, None)?;
            let property = builtins.getattr("property")?.call1((getter,))?;

            for name in ["__cache", "cache__"] {
                let member = class_member(&owner, "probe", name.to_owned(), &property)
                    .expect("a near-dunder property is a supported class member");
                assert!(matches!(
                    member.map(|member| member.kind),
                    Some(MemberKind::Property)
                ));
            }
            Ok::<(), pyo3::PyErr>(())
        })
        .expect("Python fixture setup succeeds");
    }

    #[test]
    fn signature_lookup_errors_use_the_false_fallback() {
        atune_python::init_python();
        let error = Python::attach(|py| {
            let source = CString::new(
                "class ExplodingAttribute:\n    def __getattribute__(self, name):\n        if name == '__text_signature__':\n            raise RuntimeError('signature lookup failed')\n        return object.__getattribute__(self, name)\n\nattribute = ExplodingAttribute()\n",
            )
            .expect("fixture source has no NUL byte");
            let module = PyModule::from_code(py, &source, c"test.py", c"test")
                .expect("Python fixture compiles");
            let attribute = module
                .getattr("attribute")
                .expect("Python fixture creates the attribute");
            class_member(&attribute, "probe", "value".to_owned(), &attribute)
                .expect_err("a plain object is neither callable nor a getter")
                .to_string()
        });

        assert!(error.contains("neither a callable nor a getter"), "{error}");
    }
}
