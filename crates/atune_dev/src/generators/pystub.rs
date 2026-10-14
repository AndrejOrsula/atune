//! `pystub` — the four Python package stubs under
//! `crates/atune_py/python/atune`, composed from the live module and an explicit
//! annotation table.
//!
//! # Why a generator and not a hand-written stub
//!
//! The Python surface includes classes, exception types and several dozen
//! callables. A hand-written stub rots; a fully automatic one is impossible,
//! because pyo3 knows the *names* of a binding's parameters but not their
//! *types* — `experimental-inspect` marks a `#[pymodule]`-registered module
//! `Incomplete` and hands back `def __getattr__(name: str) -> Incomplete`. So
//! this generator composes two sources:
//!
//! - **the live module**, imported through the embedded interpreter
//!   [`atune_python::init_python`] already gives the bindings' own tests — the
//!   symbol set (each module's `__all__`), the parameter names and defaults
//!   pyo3 derives into `__text_signature__` from the `#[pyo3(signature =
//!   …)]` attributes, and the docstrings pyo3 sets from `///`;
//! - **`crates/atune_dev/pystub_types.toml`**, for the annotations pyo3 cannot
//!   supply.
//!
//! No wheel is built: `append_to_inittab!` makes `import atune` resolve
//! in-process, which is what keeps this generator inside the fast `rust.yml`
//! gate.
//!
//! # Fail-closed, in both directions
//!
//! A symbol in the module with no table entry is an error naming the symbol and
//! the file to edit — never an `Any`. A table entry that matches no symbol is
//! *also* an error, so a removed binding cannot leave a stale annotation behind
//! to be silently reused by the next binding of the same name.
//!
//! # Four owned files
//!
//! Maturin's mixed-package layout copies the Python source tree into the wheel,
//! so each live module has its own generated sibling stub:
//! `__init__.pyi`, `samplers.pyi`, `schedulers.pyi`, and `pb2.pyi`. The live-module
//! introspection and table coverage pass feeds all four files. Keeping the
//! files as separate `GeneratedDoc` entries makes every path visible to the
//! `generate-all` registry and lets drift fail closed per file.
//!
//! The pure-Python Optuna adapter ships inline annotations. Its source is
//! loaded into the embedded interpreter for export/parameter coverage and API
//! links, without producing a stub or requiring Optuna during generation.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fmt::Write as _;

use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::error::{Error, Result};
use crate::generated_doc::{Framing, GeneratedDoc, repo_root};

/// The generator's name, for error messages.
const GENERATOR: &str = "pystub";

/// The annotation table, relative to the repository root.
const TABLE: &str = "crates/atune_dev/pystub_types.toml";

/// The four modules the stubs cover, parent first.
const MODULES: [&str; 4] = ["atune", "atune.samplers", "atune.schedulers", "atune.pb2"];

/// Attributes every `#[pyclass]` carries that the stub does not restate.
///
/// Deliberately short, and everything *not* on it is an error rather than a
/// silent omission: a `__init__` appearing here would mean a binding grew a
/// `#[new]` constructor, which is public API and must be typed.
///
/// The rule for admitting one is narrow: **`object` already declares it, with the
/// signature the binding gives it.** `__repr__`/`__str__` return `str` and
/// `__eq__`/`__ne__`/`__hash__` are `(object) -> bool` and `() -> int`, so a stub
/// line for any of them would restate `object`'s and tell a type checker nothing
/// it does not already know. Everything else — `__len__`, `__iter__`, an operator,
/// a `#[new]` — narrows or adds a protocol and must be typed.
///
/// The four **ordering** dunders are on the list for a subtler reason: `CPython`
/// backs all six comparisons with the one `tp_richcompare` slot, so a `#[pyclass]`
/// that defines only `__eq__` still grows `__lt__`, `__le__`, `__gt__` and `__ge__`
/// in its `__dict__` — and they return `NotImplemented`, which is `object`'s
/// behaviour and raises `TypeError` at the call site exactly as `object`'s do. They
/// are an artefact of the slot, not API this binding added. A class that means to
/// be *ordered* implements `__lt__` itself, and this table cannot tell the two
/// apart; a stub line for an ordering it does not have would be the worse error, so
/// `atune_py`'s `a_frozen_trial_is_a_value_not_an_identity` pins the `TypeError`
/// instead.
const SKIPPED_DUNDERS: [&str; 13] = [
    "__doc__",
    "__module__",
    "__weakref__",
    "__dict__",
    "__repr__",
    "__str__",
    "__eq__",
    "__ne__",
    "__hash__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
];

/// Which package module a generated stub describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StubModule {
    /// The package's `__init__.pyi`.
    Init,
    /// The `atune.samplers` sibling stub.
    Samplers,
    /// The `atune.schedulers` sibling stub.
    Schedulers,
    /// The `atune.pb2` sibling stub.
    Pb2,
}

impl StubModule {
    /// The live module's dotted import path.
    const fn dotted(self) -> &'static str {
        match self {
            Self::Init => "atune",
            Self::Samplers => "atune.samplers",
            Self::Schedulers => "atune.schedulers",
            Self::Pb2 => "atune.pb2",
        }
    }

    /// The generated file path relative to the repository root.
    const fn path(self) -> &'static str {
        match self {
            Self::Init => "crates/atune_py/python/atune/__init__.pyi",
            Self::Samplers => "crates/atune_py/python/atune/samplers.pyi",
            Self::Schedulers => "crates/atune_py/python/atune/schedulers.pyi",
            Self::Pb2 => "crates/atune_py/python/atune/pb2.pyi",
        }
    }

    /// A unique diagnostic label for this generated file.
    const fn label(self) -> &'static str {
        match self {
            Self::Init => "pystub-init",
            Self::Samplers => "pystub-samplers",
            Self::Schedulers => "pystub-schedulers",
            Self::Pb2 => "pystub-pb2",
        }
    }
}

/// One generated Python package stub.
#[derive(Debug, Clone, Copy)]
pub struct PythonStub {
    module: StubModule,
}

impl PythonStub {
    /// The package's generated `__init__.pyi`.
    pub const INIT: Self = Self {
        module: StubModule::Init,
    };

    /// The generated `atune.samplers` sibling stub.
    pub const SAMPLERS: Self = Self {
        module: StubModule::Samplers,
    };

    /// The generated `atune.schedulers` sibling stub.
    pub const SCHEDULERS: Self = Self {
        module: StubModule::Schedulers,
    };

    /// The generated `atune.pb2` sibling stub.
    pub const PB2: Self = Self {
        module: StubModule::Pb2,
    };
}

impl GeneratedDoc for PythonStub {
    fn path(&self) -> &'static str {
        self.module.path()
    }

    fn label(&self) -> &'static str {
        self.module.label()
    }

    fn framing(&self) -> Framing {
        // A `.pyi` cannot carry an HTML comment, so there is nowhere to put the
        // `<!-- Begin auto-generated … -->` pair. The whole file is generated
        // and the banner on its first line is the pragma's replacement.
        Framing::WholeFile
    }

    fn render(&self) -> Result<String> {
        let table = TypeTable::load()?;
        let surfaces = introspect()?;
        table.check_coverage(&surfaces)?;
        render_module(&table, &surfaces, self.module.dotted())
    }
}

// ---------------------------------------------------------------------------
// The annotation table
// ---------------------------------------------------------------------------

/// The annotations pyo3 cannot supply, read from [`TABLE`].
#[derive(Debug, Default)]
struct TypeTable {
    /// Candidate import lines emitted at the top of each stub, in order. Names
    /// unused by that module are removed before rendering so strict checkers do
    /// not report imports needed only by a sibling stub.
    imports: Vec<String>,
    /// Candidate lines emitted after the imports (type variables, aliases).
    prelude: Vec<String>,
    /// Module members that are themselves modules, and the generated output path
    /// that owns each sibling's annotations.
    submodules: BTreeMap<String, String>,
    /// Module-level constants (`atune.__version__`), keyed by dotted path.
    constants: BTreeMap<String, String>,
    /// One entry per callable or property, keyed by its dotted path.
    symbols: BTreeMap<String, SymbolTypes>,
}

/// One callable's (or property's) annotations.
#[derive(Debug, Default)]
struct SymbolTypes {
    /// The return annotation.
    returns: String,
    /// One annotation per parameter, keyed by name.
    params: BTreeMap<String, String>,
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
    fn load() -> Result<Self> {
        let path = repo_root().join(TABLE);
        let text = std::fs::read_to_string(&path).map_err(|source| Error::io(TABLE, source))?;
        let document: toml_edit::DocumentMut = text
            .parse()
            .map_err(|error| unclassifiable(format!("{TABLE} is not valid TOML: {error}")))?;

        let mut table = Self::default();
        for (key, item) in document.iter() {
            match key {
                "stub" => {
                    table.imports = string_array(item, "stub.imports", "imports")?;
                    table.prelude = string_array(item, "stub.prelude", "prelude")?;
                }
                "submodules" => {
                    let entries = item.as_table().ok_or_else(|| {
                        unclassifiable(format!("{TABLE}: `submodules` must be a table"))
                    })?;
                    for (name, annotation) in entries {
                        table
                            .submodules
                            .insert(name.to_owned(), string_value(annotation, name)?);
                    }
                }
                "constants" => {
                    let entries = item.as_table().ok_or_else(|| {
                        unclassifiable(format!("{TABLE}: `constants` must be a table"))
                    })?;
                    for (dotted, annotation) in entries {
                        table
                            .constants
                            .insert(dotted.to_owned(), string_value(annotation, dotted)?);
                    }
                }
                "symbols" => {
                    let entries = item.as_table().ok_or_else(|| {
                        unclassifiable(format!("{TABLE}: `symbols` must be a table"))
                    })?;
                    for (dotted, entry) in entries {
                        table
                            .symbols
                            .insert(dotted.to_owned(), Self::symbol(dotted, entry)?);
                    }
                }
                other => {
                    return Err(unclassifiable(format!(
                        "{TABLE}: unknown top-level key `{other}`; expected `stub`, `submodules`, \
                         `constants` or `symbols`"
                    )));
                }
            }
        }
        Ok(table)
    }

    /// Reads one `[symbols."…"]` entry.
    fn symbol(dotted: &str, entry: &toml_edit::Item) -> Result<SymbolTypes> {
        let entry = entry.as_table_like().ok_or_else(|| {
            unclassifiable(format!("{TABLE}: `symbols.\"{dotted}\"` must be a table"))
        })?;
        let returns = entry
            .get("returns")
            .ok_or_else(|| {
                unclassifiable(format!(
                    "{TABLE}: `symbols.\"{dotted}\"` has no `returns` annotation"
                ))
            })
            .and_then(|item| string_value(item, dotted))?;
        let mut params = BTreeMap::new();
        if let Some(item) = entry.get("params") {
            let listed = item.as_table_like().ok_or_else(|| {
                unclassifiable(format!(
                    "{TABLE}: `symbols.\"{dotted}\".params` must be a table"
                ))
            })?;
            for (name, annotation) in listed.iter() {
                params.insert(name.to_owned(), string_value(annotation, dotted)?);
            }
        }
        for (key, _) in entry.iter() {
            if key != "returns" && key != "params" {
                return Err(unclassifiable(format!(
                    "{TABLE}: `symbols.\"{dotted}\"` has an unknown key `{key}`; expected \
                     `returns` and `params`"
                )));
            }
        }
        Ok(SymbolTypes { returns, params })
    }

    /// Fails on a symbol with no entry, and on an entry with no symbol.
    fn check_coverage(&self, surfaces: &[ModuleSurface]) -> Result<()> {
        let live = self.collect_live_coverage(surfaces)?;
        Self::check_alias_coverage(&live.aliases, &live.types)?;
        self.check_symbol_coverage(&live.required)?;
        self.check_constant_coverage(&live.constants)?;
        self.check_submodule_coverage(surfaces)?;
        // Inline-typed source has no generated stub, but its parameters must
        // pass the same missing/stale annotation checks as rendered callables.
        for surface in surfaces
            .iter()
            .filter(|surface| surface.dotted == "atune.optuna")
        {
            for member in &surface.members {
                let dotted = format!("{}.{}", surface.dotted, member.name);
                callable_block(self, &dotted, member, 0)?;
            }
        }
        Ok(())
    }

    /// Collects live names while preserving module and member traversal order.
    fn collect_live_coverage(&self, surfaces: &[ModuleSurface]) -> Result<LiveCoverage> {
        let mut live = LiveCoverage::default();
        for surface in surfaces {
            for member in &surface.members {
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
                        live.types
                            .insert(format!("{}.{}", surface.dotted, member.name));
                        for nested in members {
                            live.required.insert(format!(
                                "{}.{}.{}",
                                surface.dotted, member.name, nested.name
                            ));
                        }
                    }
                }
            }
        }
        Ok(live)
    }

    /// Verifies that aliases point to canonical live classes.
    fn check_alias_coverage(
        aliases: &BTreeMap<String, String>,
        types: &BTreeSet<String>,
    ) -> Result<()> {
        for (alias, target) in aliases {
            if !types.contains(target) {
                return Err(unclassifiable(format!(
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
                return Err(unclassifiable(format!(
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
                return Err(unclassifiable(format!(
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
                return Err(unclassifiable(format!(
                    "`{name}` is in {TABLE}'s `[submodules]` but no module exports it; delete the \
                     entry"
                )));
            }
            let expected = match name.as_str() {
                "samplers" => StubModule::Samplers.path(),
                "schedulers" => StubModule::Schedulers.path(),
                "pb2" => StubModule::Pb2.path(),
                _ => {
                    return Err(unclassifiable(format!(
                        "`{name}` is in {TABLE}'s `[submodules]` but has no known generated output; add an explicit output mapping"
                    )));
                }
            };
            if path != expected {
                return Err(unclassifiable(format!(
                    "`{name}` in {TABLE}'s `[submodules]` points to `{path}`, but its generated \
                     output is `{expected}`"
                )));
            }
        }
        Ok(())
    }
}

/// The error a symbol with no table entry fails with.
fn missing(dotted: &str, section: &str) -> Error {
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

/// Wraps a message as this generator's fail-closed error.
fn unclassifiable(detail: String) -> Error {
    Error::unclassifiable(GENERATOR, detail)
}

/// Reads a TOML string, or fails naming `context`.
fn string_value(item: &toml_edit::Item, context: &str) -> Result<String> {
    item.as_str().map(ToOwned::to_owned).ok_or_else(|| {
        unclassifiable(format!(
            "{TABLE}: every annotation must be a string ({context})"
        ))
    })
}

/// Reads an array of TOML strings from `item[key]`.
fn string_array(item: &toml_edit::Item, context: &str, key: &str) -> Result<Vec<String>> {
    let Some(array) = item.get(key) else {
        return Ok(Vec::new());
    };
    let array = array
        .as_array()
        .ok_or_else(|| unclassifiable(format!("{TABLE}: `{context}` must be an array")))?;
    array
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(ToOwned::to_owned)
                .ok_or_else(|| unclassifiable(format!("{TABLE}: `{context}` must hold strings")))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The live module
// ---------------------------------------------------------------------------

/// One module's public surface, as the live interpreter reports it.
///
/// Visible to the sibling `api_links` generator, which needs the same symbol set
/// for the Python half of its map and reads it from the same live module rather
/// than from a second, wheel-shaped source.
#[derive(Debug)]
pub(super) struct ModuleSurface {
    /// The dotted module name.
    pub(super) dotted: &'static str,
    /// The module's own docstring, if it has one.
    doc: Option<String>,
    /// Its members, in `__all__` order.
    pub(super) members: Vec<Member>,
}

/// One member of a module or class.
#[derive(Debug)]
pub(super) struct Member {
    /// The attribute name.
    pub(super) name: String,
    /// Its docstring, if any.
    doc: Option<String>,
    /// The identity of a live Python class object, when this member is one.
    ///
    /// The pointer is used only while the embedded interpreter is attached: it
    /// is Python's object identity, not a value that is rendered or persisted.
    live_type_identity: Option<usize>,
    /// What kind of thing it is.
    pub(super) kind: MemberKind,
}

/// The shapes a member can take.
#[derive(Debug)]
pub(super) enum MemberKind {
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
        /// The parameters, `self` excluded.
        params: Vec<Param>,
        /// Whether the first parameter was `$self`.
        is_method: bool,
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
pub(super) struct Param {
    /// Its name.
    name: String,
    /// Its default, as pyo3 rendered it, if it has one.
    default: Option<String>,
    /// Whether a bare `*` preceded it.
    keyword_only: bool,
}

/// Reads the four native surfaces and the inline-typed Python adapter.
///
/// # Errors
///
/// [`Error::Unclassifiable`] for anything the embedded interpreter cannot be made
/// to describe: a module that will not import, a missing `__all__`, a callable
/// with no `__text_signature__`, a special method there is no rule for.
pub(super) fn introspect() -> Result<Vec<ModuleSurface>> {
    atune_python::init_python();
    Python::attach(|py| {
        let mut surfaces: Vec<ModuleSurface> = MODULES
            .iter()
            .map(|dotted| module_surface(py, dotted))
            .collect::<Result<_>>()?;
        // Pure Python owns its inline annotations, not a fifth hand-written
        // stub. Load the shipped source beside the embedded native API so its
        // exports still get coverage and generated API links without a
        // wheel or the optional Optuna dependency.
        let source = CString::new(include_str!("../../../atune_py/python/atune/optuna.py"))
            .map_err(|error| unclassifiable(format!("adapter source contains NUL: {error}")))?;
        PyModule::from_code(py, &source, c"atune/optuna.py", c"atune.optuna")
            .map_err(|error| unclassifiable(format!("cannot load adapter source: {error}")))?;
        surfaces.push(module_surface(py, "atune.optuna")?);
        canonicalize_aliases(&mut surfaces);
        Ok(surfaces)
    })
}

/// Reads one module's surface.
fn module_surface(py: Python<'_>, dotted: &'static str) -> Result<ModuleSurface> {
    let module = py.import(dotted).map_err(|error| {
        unclassifiable(format!(
            "cannot import `{dotted}` from the embedded interpreter: {error}"
        ))
    })?;
    let names: Vec<String> = module
        .getattr("__all__")
        .and_then(|all| all.extract())
        .map_err(|error| {
            unclassifiable(format!(
                "`{dotted}` has no readable `__all__`: {error}\nhint: pyo3 builds `__all__` from \
                 the `add_class`/`add_function`/`add` calls in `crates/atune_py/src/lib.rs`; if a \
                 pyo3 upgrade stopped doing that, this generator has lost its symbol registry"
            ))
        })?;

    let mut members = Vec::with_capacity(names.len());
    for name in names {
        let value = module.getattr(name.as_str()).map_err(|error| {
            unclassifiable(format!(
                "`{dotted}.{name}` is in `__all__` but absent: {error}"
            ))
        })?;
        let doc = docstring(&value)?;
        let live_type_identity = value
            .is_instance_of::<pyo3::types::PyType>()
            .then(|| value.as_ptr() as usize);
        let kind = if value.is_instance_of::<PyModule>() {
            MemberKind::Submodule
        } else if value.is_instance_of::<pyo3::types::PyType>() {
            if is_enum_class(&value) {
                enum_kind(&value, &format!("{dotted}.{name}"))?
            } else {
                class_kind(&value, &format!("{dotted}.{name}"))?
            }
        } else if value.is_instance_of::<pyo3::types::PyString>() {
            // A module-level constant. `__version__` is the only one today, and
            // the annotation still comes from the table — the value is *not*
            // rendered into the stub, because a stub that pins the version would
            // have to be regenerated on every release bump.
            MemberKind::Constant
        } else {
            callable_kind(&value, &format!("{dotted}.{name}"))?
        };
        members.push(Member {
            name,
            doc,
            live_type_identity,
            kind,
        });
    }
    Ok(ModuleSurface {
        dotted,
        doc: docstring(module.as_any())?,
        members,
    })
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
            unclassifiable(format!(
                "`{dotted}` is an enum with no readable `_member_names_`: {error}"
            ))
        })?;
    if names.is_empty() {
        return Err(unclassifiable(format!(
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
                unclassifiable(format!("`{dotted}.{name}` has no readable value: {error}"))
            })?;
        members.push((name, literal(&rendered, dotted)?));
    }
    Ok(MemberKind::Enum { mixin, members })
}

/// Reads a class's bases and members.
fn class_kind(value: &Bound<'_, PyAny>, dotted: &str) -> Result<MemberKind> {
    let bases: Vec<String> = value
        .getattr("__bases__")
        .and_then(|bases| bases.extract::<Vec<Bound<'_, PyAny>>>())
        .map_err(|error| {
            unclassifiable(format!("`{dotted}` has no readable `__bases__`: {error}"))
        })?
        .iter()
        .map(|base| {
            base.getattr("__name__")
                .and_then(|name| name.extract::<String>())
                .map_err(|error| {
                    unclassifiable(format!("a base class of `{dotted}` has no name: {error}"))
                })
        })
        .collect::<Result<Vec<String>>>()?
        .into_iter()
        .filter(|name| name != "object")
        .collect();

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
            unclassifiable(format!("`{dotted}` has no readable `__dict__`: {error}"))
        })?;

    let mut members = Vec::new();
    for (name, attribute) in own {
        // PyO3 places a #[new] signature on the class itself. Its __new__
        // slot is generic (*args, **kwargs), so render the class signature as
        // a typed __init__ instead. Other special methods still fail closed.
        if name == "__new__" {
            let constructor_path = format!("{dotted}.__init__");
            let MemberKind::Callable { params, .. } = callable_kind(value, &constructor_path)?
            else {
                return Err(unclassifiable(format!(
                    "`{dotted}` has no constructor signature"
                )));
            };
            members.push(Member {
                name: "__init__".to_owned(),
                doc: None,
                live_type_identity: None,
                kind: MemberKind::Callable {
                    params,
                    is_method: true,
                },
            });
            continue;
        }
        if name.starts_with("__") && name.ends_with("__") {
            if SKIPPED_DUNDERS.contains(&name.as_str()) {
                continue;
            }
            return Err(unclassifiable(format!(
                "`{dotted}.{name}` is a special method this generator has no rule for.\nhint: a \
                 new `__len__` or operator on a `#[pyclass]` is public API and must be \
                 typed; add it to `SKIPPED_DUNDERS` in \
                 `crates/atune_dev/src/generators/pystub.rs` only if the stub genuinely need not \
                 describe it"
            )));
        }
        let member_path = format!("{dotted}.{name}");
        let doc = docstring(&attribute)?;
        let kind = if attribute.hasattr("__text_signature__").unwrap_or(false)
            && !attribute
                .getattr("__text_signature__")
                .is_ok_and(|s| s.is_none())
        {
            callable_kind(&attribute, &member_path)?
        } else if is_descriptor(&attribute) {
            MemberKind::Property
        } else {
            return Err(unclassifiable(format!(
                "`{member_path}` is neither a callable nor a getter, and this generator has no \
                 rule for it"
            )));
        };
        members.push(Member {
            name,
            doc,
            live_type_identity: None,
            kind,
        });
    }
    members.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(MemberKind::Class { bases, members })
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
        // inspect.signature reads source functions. Remove annotations before
        // feeding the existing parameter parser; the type table still checks
        // every exported name and parameter, fail-closed in both directions.
        let inspect = value
            .py()
            .import("inspect")
            .map_err(|error| unclassifiable(format!("cannot inspect `{dotted}`: {error}")))?;
        let function = inspect
            .call_method1("isfunction", (value,))
            .and_then(|result| result.extract::<bool>())
            .map_err(|error| unclassifiable(format!("cannot inspect `{dotted}`: {error}")))?;
        if !function {
            return Err(unclassifiable(format!(
                "`{dotted}` is not a Python function"
            )));
        }
        let signature = inspect
            .call_method1("signature", (value,))
            .map_err(|error| {
                unclassifiable(format!("cannot read `{dotted}` signature: {error}"))
            })?;
        let parameters = signature
            .getattr("parameters")
            .and_then(|params| params.call_method0("values"))
            .and_then(|params| params.try_iter())
            .map_err(|error| {
                unclassifiable(format!("cannot read `{dotted}` parameters: {error}"))
            })?;
        let empty = inspect
            .getattr("Parameter")
            .and_then(|kind| kind.getattr("empty"))
            .map_err(|error| unclassifiable(format!("cannot inspect annotations: {error}")))?;
        let mut parts = Vec::new();
        for param in parameters {
            let param = param.map_err(|error| unclassifiable(error.to_string()))?;
            let kwargs = pyo3::types::PyDict::new(value.py());
            kwargs
                .set_item("annotation", &empty)
                .map_err(|error| unclassifiable(error.to_string()))?;
            parts.push(
                param
                    .call_method("replace", (), Some(&kwargs))
                    .and_then(|param| param.str())
                    .and_then(|param| param.extract::<String>())
                    .map_err(|error| unclassifiable(error.to_string()))?,
            );
        }
        format!("({})", parts.join(", "))
    } else {
        value
        .getattr("__text_signature__")
        .and_then(|signature| signature.extract())
        .map_err(|error| {
            unclassifiable(format!(
                "`{dotted}` has no `__text_signature__`: {error}\nhint: pyo3 derives it from the \
                 `#[pyo3(signature = …)]` attribute and from the Rust argument names; a callable \
                 without one cannot be described"
            ))
        })?
    };
    let (params, is_method) = parse_signature(&signature, dotted)?;
    Ok(MemberKind::Callable { params, is_method })
}

/// Parses `($self, name, low, *, log=False)` into parameters.
fn parse_signature(signature: &str, dotted: &str) -> Result<(Vec<Param>, bool)> {
    let inner = signature
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
        .ok_or_else(|| {
            unclassifiable(format!(
                "`{dotted}`'s __text_signature__ is not parenthesised: {signature}"
            ))
        })?;

    let mut params = Vec::new();
    let mut is_method = false;
    let mut keyword_only = false;
    for (index, token) in split_top_level(inner).into_iter().enumerate() {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        if token == "$self" {
            if index != 0 {
                return Err(unclassifiable(format!(
                    "`{dotted}`'s __text_signature__ has `$self` in position {index}: {signature}"
                )));
            }
            is_method = true;
            continue;
        }
        if token == "/" {
            continue;
        }
        if token == "*" {
            keyword_only = true;
            continue;
        }
        if token.starts_with('*') {
            return Err(unclassifiable(format!(
                "`{dotted}` takes `{token}`, and this generator has no rule for a variadic \
                 parameter: {signature}"
            )));
        }
        let (name, default) = match token.split_once('=') {
            Some((name, default)) => (name.trim(), Some(literal(default.trim(), dotted)?)),
            None => (token, None),
        };
        params.push(Param {
            name: name.to_owned(),
            default,
            keyword_only,
        });
    }
    Ok((params, is_method))
}

/// Accepts a default only if it is a plain Python literal.
///
/// pyo3 renders the tokens of `#[pyo3(signature = …)]` verbatim, so a default
/// that is an expression — or a `Default::default()` rendered as `<object at
/// 0x…>` — would put an address in a committed file and break determinism. Such
/// a default is an error, not something to paper over with `...`.
fn literal(default: &str, dotted: &str) -> Result<String> {
    let plain = matches!(default, "None" | "True" | "False")
        || (default.starts_with('(') && default.ends_with(')') && {
            let entries = split_top_level(&default[1..default.len() - 1]);
            entries.iter().enumerate().all(|(index, entry)| {
                let entry = entry.trim();
                if entry.is_empty() {
                    index == entries.len() - 1
                } else {
                    literal(entry, dotted).is_ok()
                }
            })
        })
        || (default.starts_with('"') && default.ends_with('"') && default.len() >= 2)
        || (default.starts_with('\'') && default.ends_with('\'') && default.len() >= 2)
        || default
            .strip_prefix('-')
            .unwrap_or(default)
            .chars()
            .all(|character| character.is_ascii_digit() || character == '.')
            && default.chars().any(|character| character.is_ascii_digit());
    if plain {
        return Ok(default.to_owned());
    }
    Err(unclassifiable(format!(
        "`{dotted}` has the default `{default}`, which is not a plain Python literal; a stub \
         cannot reproduce it and an address or an expression in a committed file would not be \
         reproducible"
    )))
}

/// Splits on commas that are not inside a bracket or a quote.
fn split_top_level(input: &str) -> Vec<String> {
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
                parts.push(std::mem::take(&mut current));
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
fn code_span_labels(doc: &str) -> String {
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
    let doc: String = doc
        .extract()
        .map_err(|error| unclassifiable(format!("a `__doc__` is not a string: {error}")))?;
    // `crates/atune_py/src/**` is Rust, so pyo3 copies rustdoc's intra-doc link
    // syntax — `[`optimize_with`](atune_facade::Study::optimize_with)`, and the
    // shortcut `[`ReevalEntry`]` — straight into `__doc__`. Published as-is
    // those become relative links to pages that do not exist, and
    // `mkdocs build --strict` rejects them (measured: four warnings, all from
    // this). `markdown::strip_intra_doc_links` is the same fail-closed rewrite
    // the three Markdown generators use, so all four treat a doc comment the
    // same way.
    let doc = crate::markdown::strip_intra_doc_links(GENERATOR, &code_span_labels(doc.trim_end()))?;
    Ok((!doc.is_empty()).then_some(doc))
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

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
fn filtered_import(line: &str, source: &str) -> Option<String> {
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
fn render(table: &TypeTable, surfaces: &[ModuleSurface]) -> Result<String> {
    render_module(table, surfaces, "atune")
}

/// Renders one of the four generated package stubs.
fn render_module(table: &TypeTable, surfaces: &[ModuleSurface], dotted: &str) -> Result<String> {
    let surface = surfaces
        .iter()
        .find(|surface| surface.dotted == dotted)
        .ok_or_else(|| unclassifiable(format!("no live module surface for `{dotted}`")))?;
    let is_package = dotted == "atune";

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

    // Import sibling stubs before any annotation refers to them. A `.pyi` is
    // not executed, but keeping names available in source order also makes the
    // output valid to tools that inspect annotations as expressions.
    let mut classes: Vec<&Member> = Vec::new();
    let mut functions: Vec<&Member> = Vec::new();
    let mut submodules: Vec<&Member> = Vec::new();
    let mut constants: Vec<&Member> = Vec::new();
    for member in &surface.members {
        match member.kind {
            MemberKind::Class { .. } | MemberKind::Enum { .. } | MemberKind::Alias { .. } => {
                classes.push(member);
            }
            MemberKind::Callable { .. } => functions.push(member),
            MemberKind::Submodule => submodules.push(member),
            MemberKind::Constant => constants.push(member),
            MemberKind::Property => {
                return Err(unclassifiable(format!(
                    "`{}.{}` is a module-level property, which this generator has no rule for",
                    surface.dotted, member.name
                )));
            }
        }
    }
    // Keep alphabetical order within each group so a one-symbol change remains
    // a one-line diff.
    classes.sort_by(|left, right| left.name.cmp(&right.name));
    functions.sort_by(|left, right| left.name.cmp(&right.name));
    submodules.sort_by(|left, right| left.name.cmp(&right.name));
    constants.sort_by(|left, right| left.name.cmp(&right.name));

    if is_package && !submodules.is_empty() {
        for member in &submodules {
            // A package stub imports sibling stubs so annotations such as
            // `samplers.Sampler` resolve to the shipped typed module rather
            // than degrading the runtime module to `ModuleType`.
            let _ = writeln!(out, "from . import {0} as {0}", member.name);
        }
        out.push('\n');
    }

    // Constants first: `__version__` is a name a reader looks up at the top of a
    // stub, and it is one line.
    if is_package && !constants.is_empty() {
        for member in constants {
            let dotted = format!("{}.{}", surface.dotted, member.name);
            let annotation = table
                .constants
                .get(&dotted)
                .ok_or_else(|| missing(&dotted, "constants"))?;
            let _ = writeln!(out, "{}: {annotation}", member.name);
        }
        out.push('\n');
    }
    for member in classes {
        out.push_str(&class_block(table, surface.dotted, member)?);
        out.push('\n');
    }
    for member in functions {
        let dotted = format!("{}.{}", surface.dotted, member.name);
        out.push_str(&callable_block(table, &dotted, member, 0)?);
        out.push('\n');
    }
    Ok(out)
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
        return Err(unclassifiable(format!("`{}` is not a class", member.name)));
    };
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
    for nested in members {
        out.push('\n');
        let dotted = format!("{module}.{}.{}", member.name, nested.name);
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
                return Err(unclassifiable(format!(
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
        .ok_or_else(|| missing(dotted, "symbols"))?;
    if !types.params.is_empty() {
        return Err(unclassifiable(format!(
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
fn callable_block(
    table: &TypeTable,
    dotted: &str,
    member: &Member,
    indent: usize,
) -> Result<String> {
    let MemberKind::Callable { params, is_method } = &member.kind else {
        return Err(unclassifiable(format!("`{dotted}` is not a callable")));
    };
    let types = table
        .symbols
        .get(dotted)
        .ok_or_else(|| missing(dotted, "symbols"))?;

    let mut rendered: Vec<String> = Vec::with_capacity(params.len() + 1);
    if *is_method {
        rendered.push("self".to_owned());
    }
    let mut star_written = false;
    for param in params {
        if param.keyword_only && !star_written {
            rendered.push("*".to_owned());
            star_written = true;
        }
        let annotation = types.params.get(&param.name).ok_or_else(|| {
            unclassifiable(format!(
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
    }
    for name in types.params.keys() {
        if !params.iter().any(|param| &param.name == name) {
            return Err(unclassifiable(format!(
                "{TABLE}: `symbols.\"{dotted}\".params` annotates `{name}`, which the binding does \
                 not take"
            )));
        }
    }

    let pad = " ".repeat(indent);
    let mut out = String::new();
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

/// Renders a docstring at `indent` columns.
///
/// Backslashes and embedded `"""` are escaped, so any `///` comment — a LaTeX
/// fragment included — round-trips into a legal Python string literal.
fn docstring_block(doc: &str, indent: usize) -> String {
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
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests may panic"
)]
mod tests {
    use super::{
        TypeTable, code_span_labels, docstring_block, filtered_import, introspect, literal,
        parse_signature, render, render_module, split_top_level,
    };

    #[test]
    fn population_stub_types_live_constructors_and_methods() {
        let surfaces = introspect().unwrap();
        let table = TypeTable::load().unwrap();
        table.check_coverage(&surfaces).unwrap();
        let stub = render_module(&table, &surfaces, "atune.pb2").unwrap();
        assert!(stub.contains("class InRunPopulation:"), "{stub}");
        assert!(stub.contains("class Ipbt:"), "{stub}");
        assert_eq!(stub.matches("def __init__(self, search_space:").count(), 2);
        assert!(stub.contains("trust_region: float | None = 0.2"), "{stub}");
        assert!(stub.contains("oversample: int = 2"), "{stub}");
        assert!(
            stub.contains("def report_start(self, slot: int, fitness: float) -> None:"),
            "{stub}"
        );
        assert_eq!(stub.matches("def snapshot(self) -> bytes:").count(), 2);
        assert_eq!(
            stub.matches("def restore(self, snapshot: bytes) -> None:")
                .count(),
            2
        );
        let init = render(&table, &surfaces).unwrap();
        assert!(init.contains("from . import pb2 as pb2"), "{init}");
    }

    #[test]
    fn a_live_class_alias_is_rendered_as_an_assignment_to_the_canonical_class() {
        let surfaces = introspect().unwrap();
        let table = TypeTable::load().unwrap();
        table.check_coverage(&surfaces).unwrap();
        let stub = render(&table, &surfaces).unwrap();
        let alias = surfaces[0]
            .members
            .iter()
            .find(|member| member.name == "TrialPruned")
            .unwrap();

        assert!(matches!(
            &alias.kind,
            super::MemberKind::Alias { target } if target == "atune.Pruned"
        ));
        assert!(stub.contains("\nTrialPruned = Pruned\n"), "{stub}");
        assert!(!stub.contains("\nclass TrialPruned"), "{stub}");
    }

    #[test]
    fn a_sampler_stub_contains_all_factory_signatures() {
        let surfaces = introspect().unwrap();
        let table = TypeTable::load().unwrap();
        table.check_coverage(&surfaces).unwrap();
        let stub = render_module(&table, &surfaces, "atune.samplers").unwrap();

        for factory in [
            "Auto", "Carbs", "CmaEs", "Dehb", "GpEi", "Grid", "Nsga2", "Nsga3", "Qmc", "Random",
            "Tpe",
        ] {
            assert!(
                stub.contains(&format!("def {factory}(")),
                "{factory}: {stub}"
            );
        }
        assert!(stub.contains("class Sampler"), "{stub}");
        assert!(
            stub.contains("from collections.abc import Sequence"),
            "{stub}"
        );
        assert!(stub.contains("from typing import Any"), "{stub}");
        assert!(!stub.contains("Callable"), "{stub}");
        assert!(!stub.contains("datetime"), "{stub}");
    }

    #[test]
    fn a_scheduler_stub_contains_all_factory_signatures() {
        let surfaces = introspect().unwrap();
        let table = TypeTable::load().unwrap();
        table.check_coverage(&surfaces).unwrap();
        let stub = render_module(&table, &surfaces, "atune.schedulers").unwrap();

        for factory in [
            "Asha",
            "Hyperband",
            "Median",
            "Patient",
            "Pbt",
            "Percentile",
            "Wilcoxon",
        ] {
            assert!(
                stub.contains(&format!("def {factory}(")),
                "{factory}: {stub}"
            );
        }
        assert!(stub.contains("class Scheduler"), "{stub}");
        assert!(
            stub.contains("from collections.abc import Sequence"),
            "{stub}"
        );
        assert!(!stub.contains("Callable"), "{stub}");
        assert!(!stub.contains("numpy"), "{stub}");
    }

    #[test]
    fn a_package_stub_imports_typed_sibling_modules() {
        let surfaces = introspect().unwrap();
        let table = TypeTable::load().unwrap();
        table.check_coverage(&surfaces).unwrap();
        let stub = render(&table, &surfaces).unwrap();

        assert!(
            stub.contains("from . import samplers as samplers"),
            "{stub}"
        );
        assert!(
            stub.contains("from . import schedulers as schedulers"),
            "{stub}"
        );
        assert!(stub.contains("sampler: samplers.Sampler | None"), "{stub}");
        assert!(
            stub.contains("scheduler: schedulers.Scheduler | None"),
            "{stub}"
        );
        assert!(stub.contains("JSONValue: TypeAlias"), "{stub}");
        assert!(
            stub.contains("from typing import Any, TypeAlias, TypeVar"),
            "{stub}"
        );
    }

    #[test]
    fn an_unknown_submodule_output_is_rejected() {
        let mut table = TypeTable::default();
        table.submodules.insert(
            "future".to_owned(),
            "crates/atune_py/python/atune/future.pyi".to_owned(),
        );
        let surfaces = vec![super::ModuleSurface {
            dotted: "atune",
            doc: None,
            members: vec![super::Member {
                name: "future".to_owned(),
                doc: None,
                live_type_identity: None,
                kind: super::MemberKind::Submodule,
            }],
        }];

        let error = table.check_coverage(&surfaces).unwrap_err();
        assert!(
            format!("{error}").contains("no known generated output"),
            "{error}"
        );
    }

    #[test]
    fn inline_adapter_exports_and_parameters_fail_closed() {
        let surfaces = introspect().unwrap();
        let mut table = TypeTable::load().unwrap();
        table.check_coverage(&surfaces).unwrap();
        let dotted = "atune.optuna.to_optuna_study";
        table.symbols.get_mut(dotted).unwrap().params.clear();
        let error = table.check_coverage(&surfaces).unwrap_err();
        assert!(format!("{error}").contains("takes `study`"), "{error}");
        table.symbols.remove(dotted);
        let error = table.check_coverage(&surfaces).unwrap_err();
        assert!(format!("{error}").contains(dotted), "{error}");
    }

    #[test]
    fn sibling_imports_drop_names_used_only_by_the_package_stub() {
        assert_eq!(
            filtered_import(
                "from collections.abc import Callable, Sequence",
                "Sequence[Any]"
            ),
            Some("from collections.abc import Sequence".to_owned())
        );
        assert_eq!(
            filtered_import("from typing import TypeAlias, TypeVar", "Sampler"),
            None
        );
    }

    #[test]
    fn a_plain_label_on_a_rust_path_becomes_a_code_span() {
        assert_eq!(
            code_span_labels("records it [pruned](atune_facade::trial::TrialState::Pruned) now"),
            "records it [`pruned`](atune_facade::trial::TrialState::Pruned) now"
        );
    }

    #[test]
    fn an_ordinary_link_and_an_existing_code_span_are_left_alone() {
        let text = "see [the guide](tutorial/install.md) and [`Study`](atune_facade::Study)";
        assert_eq!(
            code_span_labels(text),
            "see [the guide](tutorial/install.md) and [`Study`](atune_facade::Study)"
        );
    }

    #[test]
    fn a_method_signature_drops_self_and_keeps_the_keyword_marker() {
        let (params, is_method) =
            parse_signature("($self, name, low, high, *, log=False, step=None)", "probe").unwrap();
        assert!(is_method);
        let rendered: Vec<String> = params
            .iter()
            .map(|param| match &param.default {
                Some(default) => format!(
                    "{}{}={default}",
                    param.name,
                    if param.keyword_only { "*" } else { "" }
                ),
                None => param.name.clone(),
            })
            .collect();
        assert_eq!(
            rendered,
            ["name", "low", "high", "log*=False", "step*=None"]
        );
    }

    #[test]
    fn a_function_signature_has_no_self() {
        let (params, is_method) = parse_signature("(*, seed=None, gamma=0.25)", "probe").unwrap();
        assert!(!is_method);
        assert_eq!(params.len(), 2);
        assert!(params.iter().all(|param| param.keyword_only));
    }

    #[test]
    fn an_empty_signature_yields_no_parameters() {
        let (params, is_method) = parse_signature("()", "probe").unwrap();
        assert!(!is_method);
        assert!(params.is_empty());
    }

    #[test]
    fn a_variadic_parameter_is_refused() {
        let error = parse_signature("($self, *args)", "probe").unwrap_err();
        assert!(format!("{error}").contains("variadic"), "{error}");
    }

    #[test]
    fn a_comma_inside_a_string_default_does_not_split() {
        assert_eq!(
            split_top_level("a=\"x,y\", b"),
            ["a=\"x,y\"", " b"].map(str::to_owned)
        );
    }

    #[test]
    fn immutable_tuple_defaults_are_literal_and_fail_closed() {
        assert!(literal("('complete',)", "callback").is_ok());
        assert!(literal("()", "callback").is_ok());
        assert!(literal("('complete', 'pruned')", "callback").is_ok());
        assert!(literal("('complete', callback())", "callback").is_err());
        assert!(literal("(,)", "callback").is_err());
        assert!(literal("('complete',,)", "callback").is_err());
    }

    #[test]
    fn a_non_literal_default_is_refused() {
        let error = literal("<object at 0x7f>", "probe").unwrap_err();
        assert!(
            format!("{error}").contains("not a plain Python literal"),
            "{error}"
        );
        assert!(literal("-1.5", "probe").is_ok());
        assert!(literal("\"study\"", "probe").is_ok());
        assert!(literal("None", "probe").is_ok());
    }

    #[test]
    fn a_docstring_is_escaped_and_indented() {
        let block = docstring_block("First line.\n\nA \\ and a \"\"\" inside.", 4);
        assert_eq!(
            block,
            "    \"\"\"First line.\n\n    A \\\\ and a \\\"\\\"\\\" inside.\n    \"\"\"\n"
        );
    }
}
