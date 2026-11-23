//! `atune.TrialState` and `atune.StudyDirection` — the two `str` enums.
//!
//! # Why these are built from Python's `enum` module rather than declared in Rust
//!
//! A migrating reader writes `trial.state == optuna.trial.TrialState.COMPLETE`;
//! this binding has always answered with the lowercase string `"complete"`, and
//! both readings have to keep working *at once* — the string comparison this
//! crate's own tests and docs already use, and the enum comparison the Optuna
//! code brings with it. The one Python shape that satisfies both is a `str`
//! subclass whose members *are* strings:
//!
//! ```python
//! class TrialState(str, Enum):
//!     COMPLETE = "complete"
//! ```
//!
//! A `#[pyclass]` cannot be that. pyo3 classes extend `PyAny` (or another
//! pyclass), not `str`, so a Rust-side enum would have to *fake* string
//! behaviour — `__eq__`, `__hash__`, `__str__`, and every place a `str` is
//! consumed by C code (dict keys, `%`-formatting, `numpy` object columns) would
//! be a new way to be subtly not-a-string. So the classes are created at
//! module-init through Python's own `enum.Enum` functional API with `type=str`,
//! which produces exactly the class above, and the extension holds a reference
//! to each. The package's Python source layer only supplies the mixed-layout
//! import shim and generated stubs; the `enum` module is in the standard library
//! and the classes are built in process.
//!
//! Two dunders are replaced after construction, because `enum.StrEnum` (which
//! does this itself) is Python 3.11 and this wheel is `abi3-py310`:
//! `__str__` and `__format__` are set to `str`'s, so `str(TrialState.COMPLETE)`
//! and `f"{TrialState.COMPLETE}"` are both `"complete"` rather than
//! `"TrialState.COMPLETE"`. A member that prints as its own name would be a
//! member that is a string everywhere except where a user looks at it.
//!
//! # The member names, and where they come from
//!
//! Names are **Optuna's** wherever Optuna has the same concept, so that code
//! moved across keeps compiling; values are **atune's** lowercase labels, which
//! is what every accessor already returned and what `create_study(direction=…)`
//! and `get_trials(states=…)` still accept.
//!
//! | atune label | member | Optuna's name |
//! |---|---|---|
//! | `"waiting"` | `TrialState.WAITING` | `WAITING` |
//! | `"running"` | `TrialState.RUNNING` | `RUNNING` |
//! | `"paused"` | `TrialState.PAUSED` | — (Optuna has no paused state) |
//! | `"complete"` | `TrialState.COMPLETE` | `COMPLETE` |
//! | `"pruned"` | `TrialState.PRUNED` | `PRUNED` |
//! | `"failed"` | `TrialState.FAIL` | `FAIL` |
//! | `"minimize"` | `StudyDirection.MINIMIZE` | `MINIMIZE` |
//! | `"maximize"` | `StudyDirection.MAXIMIZE` | `MAXIMIZE` |
//!
//! `FAIL` is Optuna's spelling of the state atune labels `"failed"`; the member
//! carries Optuna's name and atune's value, and there is no second `FAILED`
//! member, because one concept with two spellings inside the same enum is the
//! doubling the Optuna aliases decline for the class names. `PAUSED` is atune's own — Optuna
//! has no equivalent, so none is invented for it. Optuna's `StudyDirection`
//! also carries `NOT_SET`; atune has no unset direction (a study always has at
//! least one), so that member is likewise not invented.

use atune_facade::study::Direction;
use atune_facade::trial::TrialState;
use pyo3::prelude::{
    Bound, Py, PyAny, PyAnyMethods, PyDictMethods, PyListMethods, PyResult, Python,
};
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyString, PyType};

use crate::PACKAGE;

/// The `atune.TrialState` class, built once per process.
static TRIAL_STATE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// The `atune.StudyDirection` class, built once per process.
static STUDY_DIRECTION: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// `TrialState`'s members, in life-cycle order. Each member is named by
/// [`trial_state_name`] and valued by the lowercase label the binding has
/// always returned, [`TrialState::as_str`].
///
/// [`trial_state_name`]'s exhaustive `match` is what makes a state added to the
/// core enum a compile error; this table is the second place the same addition
/// must be made. The two are checked against each other by the test that
/// asserts every label round-trips through a member.
const TRIAL_STATES: [TrialState; 6] = [
    TrialState::Waiting,
    TrialState::Running,
    TrialState::Paused,
    TrialState::Complete,
    TrialState::Pruned,
    TrialState::Failed,
];

/// The Optuna-spelled `atune.TrialState` member name for a core state.
const fn trial_state_name(state: TrialState) -> &'static str {
    match state {
        TrialState::Waiting => "WAITING",
        TrialState::Running => "RUNNING",
        TrialState::Paused => "PAUSED",
        TrialState::Complete => "COMPLETE",
        TrialState::Pruned => "PRUNED",
        TrialState::Failed => "FAIL",
    }
}

/// `StudyDirection`'s members, in the order `create_study(direction=…)` lists
/// them.
const STUDY_DIRECTIONS: [(Direction, &str, &str); 2] = [
    (Direction::Minimize, "MINIMIZE", "minimize"),
    (Direction::Maximize, "MAXIMIZE", "maximize"),
];

/// The class docstring `atune.TrialState` carries.
const TRIAL_STATE_DOC: &str = "\
A trial's life-cycle state, as a `str` enum.

Every member **is** the lowercase string this binding has always returned, so
`trial.state == \"complete\"` and `trial.state == atune.TrialState.COMPLETE` are
both true and either may be used. The members are accepted anywhere a state
label is (`study.get_trials(states=[atune.TrialState.COMPLETE])`).

The names are Optuna's where Optuna has the same state — `WAITING`, `RUNNING`,
`COMPLETE`, `PRUNED`, and `FAIL` for the state atune labels `\"failed\"`. `PAUSED`
is atune's own: a paused trial keeps its checkpoint and can be woken again, and
Optuna has no equivalent to name it after.";

/// The class docstring `atune.StudyDirection` carries.
const STUDY_DIRECTION_DOC: &str = "\
A study's optimization direction, as a `str` enum.

`MINIMIZE` and `MAXIMIZE` are the lowercase strings `create_study(direction=…)`
accepts, so `study.direction == \"minimize\"` and
`study.direction == atune.StudyDirection.MINIMIZE` are both true and either may
be used. Optuna's enum also has `NOT_SET`; an atune study always has at least
one direction, so there is nothing for that member to mean here.";

/// The live `atune.TrialState` class, building it on first use.
///
/// # Errors
///
/// Propagates any failure to reach Python's `enum` module or to build the class.
pub(crate) fn trial_state_type(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    let members: Vec<(&str, &str)> = TRIAL_STATES
        .iter()
        .map(|&state| (trial_state_name(state), state.as_str()))
        .collect();
    Ok(TRIAL_STATE
        .get_or_try_init(py, || {
            build_str_enum(py, "TrialState", TRIAL_STATE_DOC, &members).map(Bound::unbind)
        })?
        .bind(py))
}

/// The live `atune.StudyDirection` class, building it on first use.
///
/// # Errors
///
/// Propagates any failure to reach Python's `enum` module or to build the class.
pub(crate) fn study_direction_type(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    let members: Vec<(&str, &str)> = STUDY_DIRECTIONS
        .iter()
        .map(|(_, name, label)| (*name, *label))
        .collect();
    Ok(STUDY_DIRECTION
        .get_or_try_init(py, || {
            build_str_enum(py, "StudyDirection", STUDY_DIRECTION_DOC, &members).map(Bound::unbind)
        })?
        .bind(py))
}

/// The `atune.TrialState` member for a core state.
///
/// This is what every state-returning accessor hands back. It *is* a `str`, so
/// nothing that compared against `"complete"` changes meaning.
///
/// # Errors
///
/// Propagates any failure to build or read the class.
pub(crate) fn state_member(py: Python<'_>, state: TrialState) -> PyResult<Bound<'_, PyAny>> {
    trial_state_type(py)?.getattr(trial_state_name(state))
}

/// The `atune.StudyDirection` member for a core direction.
///
/// # Errors
///
/// Propagates any failure to build or read the class.
pub(crate) fn direction_member(py: Python<'_>, direction: Direction) -> PyResult<Bound<'_, PyAny>> {
    let name = match direction {
        Direction::Minimize => "MINIMIZE",
        Direction::Maximize => "MAXIMIZE",
    };
    study_direction_type(py)?.getattr(name)
}

/// Builds one `class Name(str, Enum)` through Python's functional enum API.
///
/// `enum.Enum(name, names=[(member, value), …], type=str, module=…,
/// qualname=…)` is the documented way to create an enum from data, and
/// `type=str` is what makes each member a genuine `str` instance. `module` and
/// `qualname` are passed so the class reports the dotted name a user imports it
/// under (`atune.TrialState`) rather than `enum.TrialState`, which is also what
/// lets it pickle.
///
/// # Errors
///
/// Propagates any failure to import `enum`, to call it, or to set the two
/// dunders.
fn build_str_enum<'py>(
    py: Python<'py>,
    name: &str,
    doc: &str,
    members: &[(&str, &str)],
) -> PyResult<Bound<'py, PyAny>> {
    let names = PyList::empty(py);
    append_enum_members(&names, members)?;
    build_enum_class(py, name, doc, &names)
}

fn build_enum_class<'py>(
    py: Python<'py>,
    name: &str,
    doc: &str,
    names: &Bound<'_, PyList>,
) -> PyResult<Bound<'py, PyAny>> {
    let string = py.get_type::<PyString>();
    let kwargs = enum_class_kwargs(py, names, &string, name)?;
    let class = py
        .import("enum")?
        .getattr("Enum")?
        .call((name,), Some(&kwargs))?;
    class.setattr("__doc__", doc)?;
    restore_str_methods(&class, &string)?;
    Ok(class)
}

fn restore_str_methods(class: &Bound<'_, PyAny>, string: &Bound<'_, PyType>) -> PyResult<()> {
    // `enum.StrEnum` does exactly this, and it is 3.11+; the wheel is
    // `abi3-py310`. Without it `str(TrialState.COMPLETE)` is
    // `"TrialState.COMPLETE"` — a member that is a string everywhere except
    // where a user prints it.
    class.setattr("__str__", string.getattr("__str__")?)?;
    class.setattr("__format__", string.getattr("__format__")?)?;
    Ok(())
}

fn enum_class_kwargs<'py>(
    py: Python<'py>,
    names: &Bound<'_, PyList>,
    string: &Bound<'py, PyType>,
    name: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("names", names)?;
    kwargs.set_item("type", string)?;
    kwargs.set_item("module", PACKAGE)?;
    kwargs.set_item("qualname", name)?;
    Ok(kwargs)
}

fn append_enum_members(names: &Bound<'_, PyList>, members: &[(&str, &str)]) -> PyResult<()> {
    for (member, value) in members {
        names.append((*member, *value))?;
    }
    Ok(())
}
