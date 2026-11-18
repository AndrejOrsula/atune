//! Storage-free population controllers; learner state stays with the Python host.

use atune_facade::pb2::{self, Action, Best, Explore, Feasibility};
use atune_facade::space::Assignment;
use pyo3::prelude::{
    Bound, PyAnyMethods, PyDictMethods, PyErr, PyResult, Python, pyclass, pymethods,
};
use pyo3::types::{PyBytes, PyDict};

use crate::errors::{self, AtuneError};
use crate::{convert, history, state_blob};

/// Schedules members sharing one training run, without storage or callbacks.
///
/// Search-space descriptions match `FrozenTrial.distributions`; only bounded
/// float and integer axes are supported. Fitness defaults to maximization.
/// Report every member at a boundary, then apply each `decide()` exploit by
/// copying the donor's learner into the recipient and installing its `params`.
/// The controller updates its parameters before returning; the host owns weights.
#[pyclass(module = "atune.pb2")]
#[derive(Debug)]
pub(crate) struct InRunPopulation {
    inner: pb2::InRunPopulation,
}

#[pymethods]
impl InRunPopulation {
    #[new]
    #[pyo3(signature = (search_space, members, *, direction="maximize", explore="pb2", quantile=0.25, ready_reports=2, resample_probability=0.25, candidates=256, start_fitness_input=true, max_observations=256, trust_region=0.2, initial=None, seed=0))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the constructor exposes the Rust builder's independent settings"
    )]
    fn try_new(
        search_space: &Bound<'_, PyDict>,
        members: usize,
        direction: &str,
        explore: &str,
        quantile: f64,
        ready_reports: u32,
        resample_probability: f64,
        candidates: usize,
        start_fitness_input: bool,
        max_observations: usize,
        trust_region: Option<f64>,
        initial: Option<&Bound<'_, PyDict>>,
        seed: u64,
    ) -> PyResult<Self> {
        let explore = match explore {
            "pb2" => Explore::Pb2,
            "perturb" => Explore::Perturb,
            other => {
                return Err(AtuneError::new_err(format!(
                    "InRunPopulation(explore={other:?}): expected \"pb2\" or \"perturb\""
                )));
            }
        };
        let space = history::space_from_py(search_space)?;
        let mut builder = pb2::InRunPopulation::builder(space.clone(), members)
            .direction(convert::direction_from_str(direction)?)
            .explore(explore)
            .quantile(quantile)
            .ready_reports(ready_reports)
            .resample_probability(resample_probability)
            .candidates(candidates)
            .start_fitness_input(start_fitness_input)
            .max_observations(max_observations)
            .trust_region(trust_region)
            .seed(seed);
        if let Some(initial) = initial {
            for (member, params) in initial {
                let params = params.cast::<PyDict>()?;
                let mut assignment = Assignment::new();
                for (name, value) in params {
                    let name: String = name.extract()?;
                    let spec = space.get(&name).ok_or_else(|| {
                        AtuneError::new_err(format!("initial: unknown parameter {name:?}"))
                    })?;
                    assignment.insert(
                        name,
                        history::parameter_from_py(&value, spec.distribution())?,
                    );
                }
                builder = builder.initial(member.extract()?, assignment);
            }
        }
        Ok(Self {
            inner: builder.build().map_err(errors::err_to_py)?,
        })
    }

    /// Number of population members.
    #[getter]
    fn members(&self) -> usize {
        self.inner.members()
    }

    /// Retained GP observations; staged reports join at the next decision.
    #[getter]
    fn observations(&self) -> usize {
        self.inner.observations()
    }

    /// Current parameter dict; an unknown member raises `AtuneError`.
    fn params<'py>(&self, py: Python<'py>, member: usize) -> PyResult<Bound<'py, PyDict>> {
        convert::assignment_dict(
            py,
            self.inner
                .params(member)
                .ok_or_else(|| unknown("member", member))?,
        )
    }

    /// Inherited schedule, as dicts with `progress` and `params` keys.
    fn lineage<'py>(&self, py: Python<'py>, member: usize) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .lineage(member)
            .ok_or_else(|| unknown("member", member))?
            .iter()
            .map(|entry| {
                let dict = PyDict::new(py);
                dict.set_item("progress", entry.progress)?;
                dict.set_item("params", convert::assignment_dict(py, &entry.params)?)?;
                Ok(dict)
            })
            .collect()
    }

    /// Feasible member with best own fitness since its last parameter change.
    fn best(&self) -> Option<usize> {
        self.inner.best()
    }

    /// Report monotone progress and fitness; non-finite fitness is infeasible.
    #[pyo3(signature = (member, progress, fitness, feasible=true))]
    fn report(
        &mut self,
        member: usize,
        progress: f64,
        fitness: f64,
        feasible: bool,
    ) -> PyResult<()> {
        self.inner
            .report(
                member,
                progress,
                fitness,
                Feasibility::from_feasible(feasible),
            )
            .map_err(errors::err_to_py)
    }

    /// Advance one boundary and return exploits (`recipient`, `donor`, `params`).
    /// Copy learner state before installing the returned recipient parameters.
    fn decide<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let exploits = py
            .detach(|| self.inner.decide())
            .map_err(errors::err_to_py)?;
        exploits
            .into_iter()
            .map(|exploit| {
                let dict = PyDict::new(py);
                dict.set_item("recipient", exploit.recipient)?;
                dict.set_item("donor", exploit.donor)?;
                dict.set_item("params", convert::assignment_dict(py, &exploit.params)?)?;
                Ok(dict)
            })
            .collect()
    }

    /// Compact UTF-8 JSON bytes of the Rust `StateBlob`, including kind/version.
    /// Save host learners alongside it, after applying returned exploits.
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        state_blob::encode(
            py,
            &self.inner.snapshot().map_err(errors::err_to_py)?,
            "population",
        )
    }

    /// Restore into matching space, seed, member count and builder settings.
    /// Invalid or foreign bytes raise `AtuneError` and leave state unchanged.
    fn restore(&mut self, snapshot: &Bound<'_, PyBytes>) -> PyResult<()> {
        self.inner
            .restore(&state_blob::decode(snapshot, "population")?)
            .map_err(errors::err_to_py)
    }
}

/// Synchronous iterated population-based training over fixed learner slots.
///
/// Only bounded float/integer axes are supported; fitness defaults to maximize.
/// Initially allocate fresh learners for all `slots`. For each `round()`, report
/// every start if requested, train each listed slot for `step`, then report its
/// final fitness. Apply every `decide()` action in order, then install `params`.
/// Snapshots contain controller state only: save learners and archives too.
#[pyclass(module = "atune.pb2")]
#[derive(Debug)]
pub(crate) struct Ipbt {
    inner: pb2::Ipbt,
}

#[pymethods]
impl Ipbt {
    #[new]
    #[pyo3(signature = (search_space, members, budget, initial_step, *, direction="maximize", oversample=2, quantile=0.25, patience=3, slow_window=15, shrink=0.2, perturb=0.1, random_params_on_restart=0.5, random_weights_on_restart=0.5, step_multiplier=2.0, history=100, candidates=3, seed=0))]
    #[expect(
        clippy::too_many_arguments,
        reason = "the constructor exposes the Rust builder's independent settings"
    )]
    fn try_new(
        search_space: &Bound<'_, PyDict>,
        members: usize,
        budget: f64,
        initial_step: f64,
        direction: &str,
        oversample: usize,
        quantile: f64,
        patience: u32,
        slow_window: usize,
        shrink: f64,
        perturb: f64,
        random_params_on_restart: f64,
        random_weights_on_restart: f64,
        step_multiplier: f64,
        history: usize,
        candidates: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let inner = pb2::Ipbt::builder(
            history::space_from_py(search_space)?,
            members,
            budget,
            initial_step,
        )
        .direction(convert::direction_from_str(direction)?)
        .oversample(oversample)
        .quantile(quantile)
        .patience(patience)
        .slow_window(slow_window)
        .shrink_perturb((shrink, perturb))
        .random_params_on_restart(random_params_on_restart)
        .random_weights_on_restart(random_weights_on_restart)
        .step_multiplier(step_multiplier)
        .history(history)
        .candidates(candidates)
        .seed(seed)
        .build()
        .map_err(errors::err_to_py)?;
        Ok(Self { inner })
    }

    /// Target population size (after oversampling survivors are selected).
    #[getter]
    fn members(&self) -> usize {
        self.inner.members()
    }

    /// Total fixed slots, including oversampled slots.
    #[getter]
    fn slots(&self) -> usize {
        self.inner.slots()
    }

    /// Next interval (`slots`, `step`, `evaluate_start`), or `None` at budget end.
    fn round<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .round()
            .map(|round| {
                let dict = PyDict::new(py);
                dict.set_item("slots", round.slots)?;
                dict.set_item("step", round.step)?;
                dict.set_item("evaluate_start", round.evaluate_start)?;
                Ok(dict)
            })
            .transpose()
    }

    /// Current parameters; an unknown slot raises `AtuneError`.
    fn params<'py>(&self, py: Python<'py>, slot: usize) -> PyResult<Bound<'py, PyDict>> {
        convert::assignment_dict(
            py,
            self.inner
                .params(slot)
                .ok_or_else(|| unknown("slot", slot))?,
        )
    }

    /// Report pre-training fitness when requested; use NaN for an infeasible start.
    fn report_start(&mut self, slot: usize, fitness: f64) -> PyResult<()> {
        self.inner
            .report_start(slot, fitness)
            .map_err(errors::err_to_py)
    }

    /// Report post-training fitness; non-finite values count as infeasible.
    #[pyo3(signature = (slot, fitness, feasible=true))]
    fn report(&mut self, slot: usize, fitness: f64, feasible: bool) -> PyResult<()> {
        self.inner
            .report(slot, fitness, Feasibility::from_feasible(feasible))
            .map_err(errors::err_to_py)
    }

    /// Advance after all reports; return ordered host action dicts.
    /// `kind` is `copy` (recipient/donor), `reinit` (slot/shrink/perturb),
    /// `retire` (slot), or `archive` (slot/restart). Reinit computes
    /// `w = shrink*w + perturb*w_fresh`. Apply all actions before saving state.
    fn decide<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        py.detach(|| self.inner.decide())
            .map_err(errors::err_to_py)?
            .into_iter()
            .map(|action| {
                let dict = PyDict::new(py);
                match action {
                    Action::Copy { recipient, donor } => {
                        dict.set_item("kind", "copy")?;
                        dict.set_item("recipient", recipient)?;
                        dict.set_item("donor", donor)?;
                    }
                    Action::Reinit {
                        slot,
                        shrink,
                        perturb,
                    } => {
                        dict.set_item("kind", "reinit")?;
                        dict.set_item("slot", slot)?;
                        dict.set_item("shrink", shrink)?;
                        dict.set_item("perturb", perturb)?;
                    }
                    Action::Retire { slot } => {
                        dict.set_item("kind", "retire")?;
                        dict.set_item("slot", slot)?;
                    }
                    Action::Archive { slot, restart } => {
                        dict.set_item("kind", "archive")?;
                        dict.set_item("slot", slot)?;
                        dict.set_item("restart", restart)?;
                    }
                    _ => {
                        return Err(errors::err_to_py(atune_facade::Error::Unsupported(
                            format!("unsupported IPBT action: {action:?}"),
                        )));
                    }
                }
                Ok(dict)
            })
            .collect()
    }

    /// Best checkpoint location: `member` (slot/fitness) or `archived` (restart/fitness).
    fn best<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .best()
            .map(|best| {
                let dict = PyDict::new(py);
                match best {
                    Best::Member { slot, fitness } => {
                        dict.set_item("kind", "member")?;
                        dict.set_item("slot", slot)?;
                        dict.set_item("fitness", fitness)?;
                    }
                    Best::Archived { restart, fitness } => {
                        dict.set_item("kind", "archived")?;
                        dict.set_item("restart", restart)?;
                        dict.set_item("fitness", fitness)?;
                    }
                    _ => {
                        return Err(errors::err_to_py(atune_facade::Error::Unsupported(
                            format!("unsupported IPBT best checkpoint: {best:?}"),
                        )));
                    }
                }
                Ok(dict)
            })
            .transpose()
    }

    /// Completed restart count.
    #[getter]
    fn restarts(&self) -> u32 {
        self.inner.restarts()
    }

    /// Charged campaign progress, including oversampling.
    #[getter]
    fn clock(&self) -> f64 {
        self.inner.clock()
    }

    /// Compact UTF-8 JSON bytes of the complete Rust `StateBlob`.
    /// Snapshot before `decide()` or after applying all actions. Save host
    /// learners and archives separately; pending actions are not retained.
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        state_blob::encode(
            py,
            &self.inner.snapshot().map_err(errors::err_to_py)?,
            "population",
        )
    }

    /// Restore matching space, seed and settings; invalid/foreign bytes raise
    /// `AtuneError` and leave controller state unchanged.
    fn restore(&mut self, snapshot: &Bound<'_, PyBytes>) -> PyResult<()> {
        self.inner
            .restore(&state_blob::decode(snapshot, "population")?)
            .map_err(errors::err_to_py)
    }
}

fn unknown(kind: &str, index: usize) -> PyErr {
    AtuneError::new_err(format!("unknown population {kind} {index}"))
}
