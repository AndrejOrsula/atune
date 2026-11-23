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

/// An immutable snapshot of a finished (or in-flight) trial, as Python sees it.
///
/// Mirrors `atune_facade::trial::FrozenTrial`. Categoricals cross the storage
/// boundary by **label**, never by index (see [Search
/// spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)); reading one back
/// resolves that label to a Python scalar of the type it was suggested as, under
/// the rule [`params`](FrozenTrial::params) documents.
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
    /// The per-study trial number — the determinism key.
    #[getter]
    fn number(&self) -> i128 {
        if self.detached {
            -1
        } else {
            self.inner.number.get().into()
        }
    }

    /// The trial's life-cycle state, as an [`atune.TrialState`](crate::enums)
    /// member.
    ///
    /// Each member **is** the lowercase string this accessor has always returned
    /// (`waiting`/`running`/`paused`/`complete`/`pruned`/`failed`), because
    /// `TrialState` subclasses `str` — so `trial.state == "complete"` and
    /// `trial.state == atune.TrialState.COMPLETE` are both true, and code written
    /// either way keeps working. Returning the member rather than a bare string
    /// is what makes the Optuna reading work at all.
    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        enums::state_member(py, self.inner.state)
    }

    /// The single objective value, or `None` if the trial has none yet or is
    /// multi-objective (use [`values`](FrozenTrial::values)).
    #[getter]
    pub(crate) fn value(&self) -> Option<f64> {
        self.inner.single_objective_value()
    }

    /// Every objective value, or `None` if the trial has none yet.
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

    /// The sampled parameters as a dict.
    ///
    /// A parameter reads back as the type it was suggested as: `suggest_float`
    /// gives a `float`, `suggest_int` an `int`, `suggest_bool` a `bool`, and
    /// `suggest_categorical("n", [16, 32, 64])` the `int` `32` — the same object
    /// type the objective received — so `Model(**best_trial.params)` is safe.
    ///
    /// A categorical stores a stable label plus a tagged scalar payload. Reads
    /// use that payload without parsing the label, so mixed scalar lists retain
    /// each entry's type and numeric-looking strings remain strings. Old
    /// untagged string arrays remain readable as strings; their original source
    /// types cannot be recovered.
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
    /// This is the **report-order** view, and the shape the rest of this
    /// binding's reports use;
    /// [`intermediate_values`](FrozenTrial::intermediate_values) is the same data
    /// as the `dict[step, value]` Optuna calls by that name.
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
    /// Optuna's spelling, and the one to reach for when you want to look a step
    /// up (`trial.intermediate_values[10]`) or ask which steps were reported
    /// (`.keys()`). [`intermediates`](FrozenTrial::intermediates) is the same
    /// data as an ordered `list[tuple[step, value]]`, kept because it preserves
    /// **report order** — which a dict built from it does not promise beyond
    /// insertion order — and because it is the shape the rest of this binding's
    /// reports use.
    ///
    /// A step reported twice keeps its **last** value here, as any dict build
    /// would; the list keeps both.
    ///
    /// For a multi-objective trial (any report carrying more than one value) each
    /// value is a `list[float]`, exactly as in `intermediates`: the shape is
    /// chosen once per trial, so the dict is `dict[int, float]` or
    /// `dict[int, list[float]]` and never a mixture. Taking a single component
    /// instead would keep the annotation shorter by silently dropping the other
    /// objectives, which is the trade this binding does not make.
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

    /// When the trial was created, as a timezone-aware UTC `datetime.datetime`.
    ///
    /// Optuna's `datetime_start`. `None` for a trial that has not started —
    /// a `waiting` trial created by
    /// [`enqueue`](crate::study::Study) and never claimed has no start time.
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
    /// Each value is **atune's own** description dict rather than a distribution
    /// object: a `"kind"` naming the shape, plus what that shape carries.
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
    /// **This is not Optuna's shape.** Optuna returns
    /// `dict[str, BaseDistribution]` — `FloatDistribution`/`IntDistribution`/
    /// `CategoricalDistribution` objects with attribute access (`dist.low`),
    /// `single()`, `to_external_repr()` and pickling. atune has no Python
    /// distribution classes and does not invent them here, so code that reaches
    /// for an attribute needs `dist["low"]` instead. The keys, the parameter names
    /// and the meaning of each bound are the same.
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
