use crate::error::{Error, Result};
use crate::generated_doc::{Framing, GeneratedDoc};

/// The generator's name, for error messages.
pub(super) const GENERATOR: &str = "pystub";

/// The annotation table, relative to the repository root.
pub(super) const TABLE: &str = "crates/atune_dev/pystub_types.toml";

/// The four modules the stubs cover, parent first.
pub(super) const MODULES: [&str; 4] = ["atune", "atune.samplers", "atune.schedulers", "atune.pb2"];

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
pub(super) const SKIPPED_DUNDERS: [&str; 13] = [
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

/// Wraps a message as this generator's fail-closed error.
pub(super) fn unclassifiable(detail: String) -> Error {
    Error::unclassifiable(GENERATOR, detail)
}

/// Which package module a generated stub describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StubModule {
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
    pub(super) const fn path(self) -> &'static str {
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
        let table = super::table::TypeTable::load()?;
        let surfaces = super::introspection::introspect()?;
        table.check_coverage(&surfaces)?;
        super::render::render_module(&table, &surfaces, self.module.dotted())
    }
}
