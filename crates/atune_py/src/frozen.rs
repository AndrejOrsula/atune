//! The read-only `FrozenTrial` wrapper.

use std::collections::hash_map::DefaultHasher;

use atune_facade::space::{Distribution, ParamValue};
use pyo3::prelude;
use pyo3::prelude::{
    Bound, PyAnyMethods, PyDictMethods, PyListMethods, PyResult, Python, pymethods,
};
use pyo3::types::{PyAny, PyDict, PyList};

use crate::errors::AtuneError;
use crate::{convert, dto, enums};
use atune_facade::trial;
use atune_facade::trial::TrialState;

/// An immutable snapshot of a finished or in-flight trial.
///
/// Wraps `atune_facade::trial::FrozenTrial`. A categorical parameter stores an
/// index into its labelled choices. Reading it returns the selected choice's
/// typed Python value; see [`params`](FrozenTrial::params) and [Search
/// spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/).
#[prelude::pyclass(name = "FrozenTrial", frozen, module = "atune")]
pub(crate) struct FrozenTrial {
    pub(crate) inner: trial::FrozenTrial,
    detached: bool,
}

impl FrozenTrial {
    /// Wraps a core frozen trial.
    pub(crate) const fn new(inner: trial::FrozenTrial) -> Self {
        Self {
            inner,
            detached: false,
        }
    }

    /// An immutable record constructed without any backing storage.
    pub(crate) const fn new_with_detached_trial(inner: trial::FrozenTrial) -> Self {
        Self {
            inner,
            detached: true,
        }
    }

    /// When the trial started, in epoch milliseconds, or `None` if it has not.
    ///
    /// Core records a *creation* time on every record, including one that no
    /// worker has claimed yet, so the start is the creation time of a trial that
    /// has actually begun — and a `waiting` trial (an enqueued template nothing
    /// has picked up, or one the sampler declined to fill) reports `None` rather
    /// than a start it never had, which is also Optuna's answer for it.
    const fn start_millis(&self) -> Option<u64> {
        match self.inner.state {
            TrialState::Waiting => None,
            // Lifecycle reservation cleanup records a diagnosable `Failed`
            // trial without ever claiming it. Such a record has neither an
            // owner nor a heartbeat, so its creation timestamp is not a start.
            TrialState::Failed
                if self.inner.worker.is_none() && self.inner.heartbeat_millis.is_none() =>
            {
                None
            }
            _ => Some(self.inner.created_at_millis),
        }
    }

    /// `true` when any intermediate report carried more than one value.
    ///
    /// The per-trial shape switch both intermediate accessors read, so the list
    /// and the dict can never disagree about whether a step's value is a float or
    /// a list of them.
    fn multi_objective_reports(&self) -> bool {
        self.inner
            .intermediates
            .iter()
            .any(|intermediate| intermediate.values.len() > 1)
    }
}

#[pymethods]
impl FrozenTrial {
    /// The per-study trial number, used as a determinism key.
    ///
    /// Detached records returned by `atune.create_trial` keep number `-1`,
    /// including after they are added to a study.
    #[getter]
    fn number(&self) -> i128 {
        if self.detached {
            -1
        } else {
            self.inner.number.get().into()
        }
    }

    /// The trial state as an [`atune.TrialState`](crate::enums) member.
    ///
    /// Members subclass `str` and contain the lowercase state names
    /// (`waiting`, `running`, `paused`, `complete`, `pruned`, and `failed`).
    /// Both `trial.state == "complete"` and
    /// `trial.state == atune.TrialState.COMPLETE` are true.
    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        enums::state_member(py, self.inner.state)
    }

    /// The single objective value for a complete or pruned trial. A pruned
    /// trial uses its recorded values, or its last intermediate when none were
    /// recorded. Returns `None` for other states, when no value is available, or
    /// when the objective vector does not have exactly one value. Use
    /// [`values`](FrozenTrial::values) for multiple objectives.
    #[getter]
    pub(crate) fn value(&self) -> Option<f64> {
        self.inner.single_objective_value()
    }

    /// Recorded objective values for a complete or pruned trial, or `None` for
    /// other states or when no value is available. A pruned trial uses its last
    /// intermediate when it has no recorded values.
    #[getter]
    fn values(&self) -> Option<Vec<f64>> {
        self.inner.objective_value().map(<[f64]>::to_vec)
    }

    /// The declared constraint values, or `None` when this trial has no
    /// constraint declaration.
    #[getter]
    fn constraints(&self) -> Option<Vec<f64>> {
        self.inner.declared_constraints().map(<[f64]>::to_vec)
    }

    /// The failure message for a `failed` trial, else `None`. Preserved on
    /// purpose — a failed trial keeps the most interesting data a run produces.
    #[getter]
    fn error(&self) -> Option<String> {
        self.inner.error.clone()
    }

    /// User-owned JSON metadata attached to this trial.
    #[getter]
    fn user_attrs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        dto::user_attrs_dict(py, &self.inner.user_attrs)
    }

    /// Stable categorical labels as `{name: (choices, selected_label)}`.
    ///
    /// Unlike [`params`](FrozenTrial::params), this read keeps storage labels
    /// rather than typed scalar payloads. Rust-created histories may use a
    /// custom label for a scalar, or several labels for the same scalar. The
    /// Optuna reading adapter needs these exact labels to match file exports.
    /// Boolean distributions are not categorical label sets and are omitted.
    /// Returns a new dict and choice lists; inconsistent records raise.
    #[getter]
    fn categorical_labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, param) in &self.inner.params {
            let ParamValue::Cat(index) = param else {
                continue;
            };
            let Some(Distribution::Cat { choices }) = self.inner.distributions.get(name) else {
                return Err(AtuneError::new_err(format!(
                    "categorical parameter {name:?} has no categorical distribution"
                )));
            };
            let label = usize::try_from(*index)
                .ok()
                .and_then(|index| choices.as_slice().get(index))
                .ok_or_else(|| {
                    AtuneError::new_err(format!(
                        "categorical parameter {name:?} has an invalid choice index"
                    ))
                })?;
            dict.set_item(name, (choices.as_slice().to_vec(), label))?;
        }
        Ok(dict)
    }

    /// Sampled parameters as a dict.
    ///
    /// Each value keeps the type used to suggest it: `suggest_float` returns a
    /// `float`, `suggest_int` an `int`, `suggest_bool` a `bool`, and
    /// `suggest_categorical("n", [16, 32, 64])` the integer `32`. This lets you
    /// pass parameters directly to `Model(**best_trial.params)`.
    ///
    /// Categoricals store a stable label and a tagged scalar payload. Reads use
    /// the payload, so mixed scalar lists keep each value's type and
    /// numeric-looking strings remain strings. Older untagged string arrays are
    /// read as strings because their original types cannot be recovered.
    #[getter]
    pub(crate) fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, value) in &self.inner.params {
            set_trial_param(py, &dict, &self.inner, name, value)?;
        }
        Ok(dict)
    }

    /// The intermediate reports as a list of `(step, value)` tuples.
    ///
    /// For a single-objective trial each entry is `(int, float)`; for a
    /// multi-objective one (any report carrying more than one value) each entry
    /// is `(int, list[float])`, so the list has a single, consistent shape.
    ///
    /// Entries follow report order. Other binding reports use this list shape.
    /// [`intermediate_values`](FrozenTrial::intermediate_values) exposes the
    /// same data as Optuna's `dict[step, value]`.
    #[getter]
    fn intermediates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let multi = self.multi_objective_reports();
        let list = PyList::empty(py);
        for intermediate in &self.inner.intermediates {
            if multi {
                list.append((intermediate.step, intermediate.values.clone()))?;
            } else {
                let value = intermediate.values.first().copied().unwrap_or(f64::NAN);
                list.append((intermediate.step, value))?;
            }
        }
        Ok(list)
    }

    /// The intermediate reports as a `dict[step, value]`.
    ///
    /// This uses Optuna's name and supports lookups such as
    /// `trial.intermediate_values[10]` and `.keys()`.
    /// [`intermediates`](FrozenTrial::intermediates) returns the same reports as
    /// an ordered `list[tuple[step, value]]`, preserving report order.
    ///
    /// Reporting a step again replaces its value in place. Both views contain
    /// one entry per step.
    ///
    /// For multi-objective trials, each value is a `list[float]`. The shape is
    /// consistent within a trial: either `dict[int, float]` or
    /// `dict[int, list[float]]`.
    #[getter]
    fn intermediate_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let multi = self.multi_objective_reports();
        let dict = PyDict::new(py);
        for intermediate in &self.inner.intermediates {
            if multi {
                dict.set_item(intermediate.step, intermediate.values.clone())?;
            } else {
                dict.set_item(
                    intermediate.step,
                    intermediate.values.first().copied().unwrap_or(f64::NAN),
                )?;
            }
        }
        Ok(dict)
    }

    /// The largest reported step, or `None` if the trial reported nothing.
    ///
    /// The last *step*, not the last report: a trial that reported steps out of
    /// order still answers with the highest one, which is what "how far did this
    /// trial get?" asks.
    #[getter]
    fn last_step(&self) -> Option<u64> {
        self.inner
            .intermediates
            .iter()
            .map(|intermediate| intermediate.step)
            .max()
    }

    /// The creation time of a trial that started, as a timezone-aware UTC
    /// `datetime.datetime`, or `None` if it did not start.
    ///
    /// Optuna's `datetime_start`. Returns `None` for an unclaimed `waiting`
    /// trial and for a `failed` trial that has no worker and no heartbeat.
    ///
    /// The value is **aware**, with `tzinfo=datetime.timezone.utc`: core records
    /// an unambiguous epoch instant, and a naive value would invite reading it as
    /// local time. Optuna's are naive local times, so a comparison against one of
    /// those raises rather than silently comparing two different scales.
    #[getter]
    fn datetime_start<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.start_millis()
            .map(|millis| convert::datetime_from_millis(py, millis))
            .transpose()
    }

    /// When the trial finished, as a timezone-aware UTC `datetime.datetime`.
    ///
    /// Optuna's `datetime_complete`, and `None` while the trial is unfinished. As
    /// with [`datetime_start`](FrozenTrial::datetime_start) the value is aware
    /// UTC. A `pruned` or `failed` trial has one too — it finished, it just did
    /// not complete.
    #[getter]
    fn datetime_complete<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inner
            .finished_at_millis
            .map(|millis| convert::datetime_from_millis(py, millis))
            .transpose()
    }

    /// How long the trial took, as a `datetime.timedelta`, or `None` unless it
    /// has both a start and a finish.
    ///
    /// Optuna's `duration`. Computed as
    /// `datetime_complete - datetime_start` — the subtraction of the two objects
    /// this class hands out, so the three accessors cannot drift apart, and so no
    /// millisecond arithmetic of ours can overflow.
    #[getter]
    fn duration<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let (Some(start), Some(finish)) = (self.start_millis(), self.inner.finished_at_millis)
        else {
            return Ok(None);
        };
        let start = convert::datetime_from_millis(py, start)?;
        let finish = convert::datetime_from_millis(py, finish)?;
        Ok(Some(finish.sub(start)?))
    }

    /// The distribution each parameter was sampled from, as
    /// `dict[str, dict[str, Any]]`.
    ///
    /// Recorded per trial, because a define-by-run space may differ from trial to
    /// trial, and holding exactly the parameters [`params`](FrozenTrial::params)
    /// holds.
    ///
    /// Each value is an atune description dict with a `"kind"` field and the
    /// fields for that distribution.
    ///
    /// ```python
    /// {"lr":  {"kind": "float", "low": 1e-05, "high": 0.1, "log": True, "step": None},
    ///  "n":   {"kind": "int", "low": 1, "high": 8, "log": False, "step": 1},
    ///  "opt": {"kind": "categorical", "choices": ["adam", "sgd"]},
    ///  "amp": {"kind": "bool"}}
    /// ```
    ///
    /// `choices` entries carry the exact tagged scalar types `params` gives
    /// them; labels are never parsed to guess a type.
    ///
    /// Optuna returns `dict[str, BaseDistribution]` with
    /// `FloatDistribution`, `IntDistribution`, and `CategoricalDistribution`
    /// objects. These objects support attribute access such as `dist.low`,
    /// `single()`, `to_external_repr()`, and pickling. atune has no Python
    /// distribution classes, so access bounds by key, for example
    /// `dist["low"]`. The keys, parameter names, and bounds have the same
    /// meanings as in Optuna.
    #[getter]
    fn distributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, distribution) in &self.inner.distributions {
            dict.set_item(name, convert::distribution_dict(py, distribution)?)?;
        }
        Ok(dict)
    }

    /// A short repr naming the trial number and state.
    fn __repr__(&self) -> String {
        format!(
            "<atune.FrozenTrial number={} state={}>",
            self.number(),
            self.inner.state.as_str()
        )
    }

    /// Value equality over the whole record, as Optuna's `FrozenTrial` has.
    ///
    /// Every read of a study builds fresh wrappers, so
    /// `study.trials[0] == study.trials[0]` compared **identities** and was
    /// `False` — for two snapshots of one trial, which is the comparison a caller
    /// writing `assert best in study.trials` or diffing two reads actually means.
    /// The core record derives `PartialEq`, and this defers to it: two trials are
    /// equal when every field is, `state`, `values`, `intermediates` and
    /// timestamps included. A trial that is still running therefore stops being
    /// equal to the snapshot taken before it finished, which is the honest answer
    /// — a snapshot is of a moment, not of an identity.
    ///
    /// Anything that is not a `FrozenTrial` compares unequal rather than raising.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Self>().is_ok_and(|other| {
            self.detached == other.get().detached && self.inner == other.get().inner
        })
    }

    /// Hashes the identity that every value-equal pair shares.
    ///
    /// `__eq__` compares the whole record, but a record's `id` and `number` are
    /// fixed at creation, so two equal trials always agree on them — which is all
    /// `hash(a) == hash(b)` for `a == b` requires. Hashing the mutable fields
    /// instead would be legal and useless: the objective values are `f64`, and a
    /// key whose hash changes as the trial finishes is a key that gets lost in the
    /// dict it was put in.
    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        self.inner.study.get().hash(&mut hasher);
        self.inner.id.get().hash(&mut hasher);
        self.inner.number.get().hash(&mut hasher);
        hasher.finish()
    }
}

fn set_trial_param(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    trial: &trial::FrozenTrial,
    name: &str,
    value: &ParamValue,
) -> PyResult<()> {
    match value {
        ParamValue::F64(value) => dict.set_item(name, *value),
        ParamValue::I64(value) => dict.set_item(name, *value),
        ParamValue::Bool(value) => dict.set_item(name, *value),
        ParamValue::Cat(index) => set_categorical_param(py, dict, trial, name, *index),
    }
}

fn set_categorical_param(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    trial: &trial::FrozenTrial,
    name: &str,
    index: u32,
) -> PyResult<()> {
    let choices = trial.distributions.get(name).and_then(|dist| match dist {
        Distribution::Cat { choices } => Some(choices),
        _ => None,
    });
    // The resolution lives in one helper shared with
    // `Study.trials_dataframe`, so the two reads of the same
    // categorical can never disagree about its type.
    let resolved = match choices {
        Some(choices) => convert::categorical_value(py, choices, index)?,
        None => None,
    };
    match resolved {
        Some(value) => dict.set_item(name, value),
        // No recorded choice set to resolve against: fall back to
        // the raw index rather than dropping the parameter.
        None => dict.set_item(name, index),
    }
}
