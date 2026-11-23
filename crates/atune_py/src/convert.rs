//! Value conversions across the FFI boundary.

use atune_facade::objective::Outcome;
use atune_facade::space::{Assignment, CatChoiceValue, CatChoices, Distribution, ParamValue};
use atune_facade::study::Direction;
use atune_facade::trial::TrialState;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::{
    Bound, IntoPyObject, PyAnyMethods, PyDictMethods, PyListMethods, PyResult, PyTypeMethods,
    Python,
};
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyList, PyString};

use crate::errors::AtuneError;
use atune_facade::auto_sampler::SamplerChoice;

/// Numeric controller assignments as ordinary Python scalars, preserving types.
/// Controllers accept only float/int axes; refuse an unexpected domain value.
pub(crate) fn assignment_dict<'py>(
    py: Python<'py>,
    assignment: &Assignment,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in assignment {
        match value {
            ParamValue::F64(value) => dict.set_item(name, *value)?,
            ParamValue::I64(value) => dict.set_item(name, *value)?,
            _ => {
                return Err(AtuneError::new_err(
                    "population parameter must be float or int",
                ));
            }
        }
    }
    Ok(dict)
}

/// Parses a single `"minimize"`/`"maximize"` string into a [`Direction`].
///
/// # Errors
///
/// [`AtuneError`] naming the offending string when it is neither label.
pub(crate) fn direction_from_str(direction: &str) -> PyResult<Direction> {
    match direction {
        "minimize" => Ok(Direction::Minimize),
        "maximize" => Ok(Direction::Maximize),
        other => Err(AtuneError::new_err(format!(
            "unknown direction {other:?}: expected \"minimize\" or \"maximize\""
        ))),
    }
}

/// `atune doctor --sampler`'s spellings and the facade's
/// [`SamplerChoice`](atune_facade::auto_sampler::SamplerChoice) each names.
const SAMPLER_CHOICES: [(&str, SamplerChoice); 7] = {
    use atune_facade::auto_sampler::SamplerChoice;
    [
        ("random", SamplerChoice::Random),
        ("tpe", SamplerChoice::Tpe),
        ("qmc", SamplerChoice::Qmc),
        ("grid", SamplerChoice::Grid),
        ("nsga2", SamplerChoice::Nsga2),
        ("gp", SamplerChoice::GpEi),
        ("cmaes", SamplerChoice::Cmaes),
    ]
};

/// Parses `Study.diagnose(sampler=...)`, spelled as `atune doctor --sampler`
/// spells it, into the facade's [`SamplerChoice`](atune_facade::auto_sampler::SamplerChoice).
///
/// # Errors
///
/// [`AtuneError`] naming the offending string and the accepted names when it
/// is none of them.
pub(crate) fn sampler_choice_from_str(sampler: &str) -> PyResult<SamplerChoice> {
    SAMPLER_CHOICES
        .iter()
        .find(|(name, _)| *name == sampler)
        .map(|(_, choice)| *choice)
        .ok_or_else(|| {
            let names: Vec<&str> = SAMPLER_CHOICES.iter().map(|(name, _)| *name).collect();
            AtuneError::new_err(format!(
                "unknown sampler {sampler:?}: expected one of {names:?}"
            ))
        })
}

/// Parses the study direction value shared by both keyword spellings.
/// A string is tried before the sequence because strings are themselves iterable.
pub(crate) fn directions_from_py(direction: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Direction>> {
    let Some(direction) = direction else {
        return Ok(vec![Direction::Minimize]);
    };
    if let Ok(single) = direction.extract::<String>() {
        return Ok(vec![direction_from_str(&single)?]);
    }
    let list = direction
        .extract::<Vec<String>>()
        .map_err(|_| AtuneError::new_err("direction must be a string or a sequence of strings"))?;
    if list.is_empty() {
        return Err(AtuneError::new_err("direction list must not be empty"));
    }
    list.iter().map(|entry| direction_from_str(entry)).collect()
}

/// Interprets an objective's Python return value as an [`Outcome`].
///
/// A single `float` (or `int`, which Python promotes) is a single-objective
/// result; a `list`/`tuple` of floats is the multi-objective vector. Anything
/// else is rejected with a message rather than guessed at — values crossing the
/// boundary must not be silently coerced.
///
/// # Errors
///
/// Returns the human-readable reason string when the value is neither a float
/// nor a sequence of floats; the caller turns it into a failed trial.
pub(crate) fn outcome_from_py(value: &Bound<'_, PyAny>) -> Result<Outcome, String> {
    if let Ok(single) = value.extract::<f64>() {
        return Ok(Outcome::from(single));
    }
    if let Ok(values) = value.extract::<Vec<f64>>() {
        return Ok(Outcome::new(values));
    }
    Err(format!(
        "objective must return a float or a sequence of floats, got a {}",
        value
            .get_type()
            .name()
            .map_or_else(|_| "value".to_owned(), |name| name.to_string())
    ))
}

/// Every state label [`TrialState::as_str`] can produce, in life-cycle order.
///
/// Kept beside [`state_from_str`] so that a state added to the core enum forces
/// its `match` and the message it prints to be revisited together.
pub(crate) const STATE_LABELS: [&str; 6] = [
    "waiting", "running", "paused", "complete", "pruned", "failed",
];

/// Parses one of [`STATE_LABELS`] back into a [`TrialState`].
///
/// The inverse of [`TrialState::as_str`], for `Study.get_trials(states=…)`. An unknown
/// label is an error naming every valid one rather than a filter that matches
/// nothing: a typo should not quietly produce an empty result.
///
/// # Errors
///
/// [`AtuneError`] naming the offending label and the valid set.
pub(crate) fn state_from_str(state: &str) -> PyResult<TrialState> {
    match state {
        "waiting" => Ok(TrialState::Waiting),
        "running" => Ok(TrialState::Running),
        "paused" => Ok(TrialState::Paused),
        "complete" => Ok(TrialState::Complete),
        "pruned" => Ok(TrialState::Pruned),
        "failed" => Ok(TrialState::Failed),
        other => Err(AtuneError::new_err(format!(
            "unknown trial state {other:?}: expected one of {}",
            STATE_LABELS
                .iter()
                .map(|label| format!("{label:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// An epoch-milliseconds instant as a timezone-**aware** UTC
/// `datetime.datetime`.
///
/// Core records times as `u64` milliseconds since the Unix epoch
/// ([`Clock`](atune_facade::clock::Clock)); Python callers expect the objects
/// `datetime` gives them, so the conversion happens here rather than handing an
/// integer back and calling it compatible. The result is *aware* (`tzinfo` is
/// `datetime.timezone.utc`), because the underlying instant is unambiguously UTC
/// and a naive value would invite a local-time reading of it.
///
/// Built as `epoch + timedelta(milliseconds=…)` rather than through
/// `fromtimestamp(millis / 1000)`, so no float division rounds the millisecond
/// away, and so the arithmetic that could overflow is Python's (which raises)
/// rather than a Rust cast (which would wrap or panic).
///
/// # Errors
///
/// Propagates the `OverflowError` Python raises for a millisecond count outside
/// `datetime`'s representable range, and any failure to reach the module.
pub(crate) fn datetime_from_millis(py: Python<'_>, millis: u64) -> PyResult<Bound<'_, PyAny>> {
    let module = py.import("datetime")?;
    let utc = module.getattr("timezone")?.getattr("utc")?;
    let epoch = module
        .getattr("datetime")?
        .call_method1("fromtimestamp", (0, utc))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("milliseconds", millis)?;
    let delta = module.getattr("timedelta")?.call((), Some(&kwargs))?;
    epoch.add(delta)
}

/// One recorded [`Distribution`] as **atune's own** description dict.
///
/// atune has no Python distribution classes, so this is deliberately data rather
/// than a class hierarchy: a dict with a `"kind"` key naming the shape and the
/// bounds or choices that shape carries.
///
/// | `kind` | further keys |
/// |---|---|
/// | `"float"` | `low`, `high` (floats), `log` (bool), `step` (float or `None`) |
/// | `"int"` | `low`, `high` (ints), `log` (bool), `step` (int, at least `1`) |
/// | `"categorical"` | `choices` (a list) |
/// | `"bool"` | — |
///
/// `choices` entries carry the same types
/// [`FrozenTrial.params`](crate::frozen::FrozenTrial) gives them, resolved by
/// [`categorical_value`], so a choice list and the parameter value read out of it
/// can never disagree. A label that cannot be resolved contributes its raw index,
/// the same fallback `params` uses.
///
/// **How this differs from Optuna.** Optuna's `FrozenTrial.distributions` is a
/// `dict[str, BaseDistribution]` of `FloatDistribution`/`IntDistribution`/
/// `CategoricalDistribution` *objects*, with attribute access
/// (`dist.low`), `single()`, `to_external_repr()` and pickling. These dicts have
/// none of that; they are for reading and printing, keyed the same way.
///
/// # Errors
///
/// Propagates any failure to build a Python object.
pub(crate) fn distribution_dict<'py>(
    py: Python<'py>,
    distribution: &Distribution,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    match distribution {
        Distribution::Float {
            low,
            high,
            log,
            step,
        } => numeric_distribution_dict(&dict, "float", *low, *high, *log, step.as_ref())?,
        Distribution::Int {
            low,
            high,
            log,
            step,
        } => numeric_distribution_dict(&dict, "int", *low, *high, *log, *step)?,
        Distribution::Cat { choices } => categorical_distribution_dict(py, &dict, choices)?,
        Distribution::Bool => dict.set_item("kind", "bool")?,
    }
    Ok(dict)
}

fn numeric_distribution_dict<'py, L, H, S>(
    dict: &Bound<'py, PyDict>,
    kind: &'py str,
    low: L,
    high: H,
    log: bool,
    step: S,
) -> PyResult<()>
where
    L: IntoPyObject<'py>,
    H: IntoPyObject<'py>,
    S: IntoPyObject<'py>,
{
    dict.set_item("kind", kind)?;
    dict.set_item("low", low)?;
    dict.set_item("high", high)?;
    dict.set_item("log", log)?;
    dict.set_item("step", step)?;
    Ok(())
}

fn categorical_distribution_dict<'py>(
    py: Python<'py>,
    dict: &Bound<'py, PyDict>,
    choices: &CatChoices,
) -> PyResult<()> {
    dict.set_item("kind", "categorical")?;
    let list = PyList::empty(py);
    for index in 0..u32::try_from(choices.as_slice().len()).unwrap_or(u32::MAX) {
        match categorical_value(py, choices, index)? {
            Some(value) => list.append(value)?,
            // `index` walks the choice set's own length; this fallback keeps a
            // future representation change readable without a panic.
            None => list.append(index)?,
        }
    }
    dict.set_item("choices", list)?;
    Ok(())
}

/// The canonical string label of a categorical choice.
///
/// `suggest_categorical` accepts native Python scalars (`str`/`int`/`float`/
/// `bool`) and stores each as its `str(x)`. The stored label only has to be
/// stable and distinct within a study — the *original* Python object is handed
/// back to the caller by index, so the label never has to round-trip *within*
/// the objective. Two choices that stringify identically
/// collide, and the core categorical constructor rejects the duplicate.
///
/// Reading a *finished* trial back is the other direction, and
/// [`categorical_value`] is the rule for it.
///
/// # Errors
///
/// Propagates any error from Python's `str()`.
pub(crate) fn choice_label(value: &Bound<'_, PyAny>) -> PyResult<String> {
    value.str()?.extract::<String>()
}

/// Converts one supported Python categorical choice into its durable label and
/// exact scalar payload.
///
/// Supported values are exactly Python `bool`, an `int` fitting `i64`, a finite
/// `float`, and `str`. `bool` is tested before `int` because Python makes it an
/// integer subclass. Arbitrary objects are rejected instead of being persisted
/// only through `str(object)`, which cannot reconstruct their type later.
///
/// # Errors
///
/// [`AtuneError`] for an unsupported scalar, an integer outside `i64`, or a
/// non-finite float. No distribution is written before this conversion has
/// succeeded for every choice.
pub(crate) fn categorical_choice(value: &Bound<'_, PyAny>) -> PyResult<(String, CatChoiceValue)> {
    let label = choice_label(value)?;
    let payload = categorical_payload(value, &label)?;
    Ok((label, payload))
}

fn categorical_payload(value: &Bound<'_, PyAny>, label: &str) -> PyResult<CatChoiceValue> {
    if value.is_instance_of::<PyBool>() {
        return Ok(CatChoiceValue::Bool(value.extract::<bool>()?));
    }
    if value.is_instance_of::<PyInt>() {
        return categorical_integer_payload(value, label);
    }
    if value.is_instance_of::<PyFloat>() {
        return categorical_float_payload(value, label);
    }
    if value.is_instance_of::<PyString>() {
        return Ok(CatChoiceValue::String(value.extract::<String>()?));
    }
    {
        let kind = value
            .get_type()
            .name()
            .map_or_else(|_| "value".to_owned(), |name| name.to_string());
        Err(AtuneError::new_err(format!(
            "categorical choices must be bool, int, finite float, or str; got {kind}"
        )))
    }
}

fn categorical_integer_payload(value: &Bound<'_, PyAny>, label: &str) -> PyResult<CatChoiceValue> {
    value
        .extract::<i64>()
        .map(CatChoiceValue::I64)
        .map_err(|_| {
            AtuneError::new_err(format!(
                "categorical integer choice {label:?} is outside the supported i64 range"
            ))
        })
}

fn categorical_float_payload(value: &Bound<'_, PyAny>, label: &str) -> PyResult<CatChoiceValue> {
    let number = value.extract::<f64>()?;
    if !number.is_finite() {
        return Err(AtuneError::new_err(format!(
            "categorical float choice {label:?} must be finite"
        )));
    }
    Ok(CatChoiceValue::F64(number))
}

/// Resolves the categorical choice at `index` from its recorded scalar payload.
///
/// Labels are never parsed. Numeric-looking strings therefore remain strings,
/// mixed scalar lists retain each entry's own type, and a legacy untagged choice
/// array reads as strings because the original types are unrecoverable.
///
/// Returns `None` when `index` is out of the choice set's range, which leaves
/// the caller to decide on a fallback rather than inventing a value here.
///
/// # Errors
///
/// Propagates any failure to build the Python object.
pub(crate) fn categorical_value<'py>(
    py: Python<'py>,
    choices: &CatChoices,
    index: u32,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(value) = choices.value(index) else {
        return Ok(None);
    };
    let value = match value {
        CatChoiceValue::Bool(value) => value.into_bound_py_any(py)?,
        CatChoiceValue::I64(value) => value.into_bound_py_any(py)?,
        CatChoiceValue::F64(value) => value.into_bound_py_any(py)?,
        CatChoiceValue::String(value) => value.into_bound_py_any(py)?,
    };
    Ok(Some(value))
}
