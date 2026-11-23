//! Read-only report objects returned by `Study.reevaluate` (and its estimand
//! siblings `Study.evaluate_checkpoints` and `Study.replay_recipes`),
//! `Study.lineage`, and `Study.resource_ledger`.
//!
//! These are thin, immutable Python views over the core report types
//! (`atune_facade::study::{FinalReport, ReevalEntry, LineageEntry,
//! ResourceLedger}`), resolving
//! the core's storage-global [`TrialId`](atune_facade::id::TrialId)s to the
//! per-study **numbers** a Python caller reasons in.

use std::collections::BTreeMap;

use crate::enums;
use atune_facade::id::TrialNumber;
use atune_facade::study;
use atune_facade::study::{FinalReport, LineageEntry};
use atune_facade::trial::TrialState;
use pyo3::prelude;
use pyo3::prelude::{Bound, Py, PyAny, PyListMethods, PyResult, Python, pymethods};
use pyo3::types::PyList;

/// One configuration's tune-vs-test comparison, an entry of a [`ReevalReport`].
#[prelude::pyclass(name = "ReevalEntry", frozen, module = "atune")]
pub(crate) struct ReevalEntry {
    /// The trial's per-study number.
    #[pyo3(get)]
    number: u64,
    /// Its objective aggregated over the tune seeds — what the sampler saw.
    #[pyo3(get)]
    tune_value: f64,
    /// Its objective aggregated over the disjoint test seeds.
    #[pyo3(get)]
    test_value: f64,
    /// The signed overfit gap: positive when tuning looked better than it held
    /// up under the held-out seeds.
    #[pyo3(get)]
    overfit_gap: f64,
}

impl ReevalEntry {
    /// Wraps a core [`ReevalEntry`](atune_facade::study::ReevalEntry).
    pub(crate) const fn new(entry: &study::ReevalEntry) -> Self {
        Self {
            number: entry.number.get(),
            tune_value: entry.tune_value,
            test_value: entry.test_value,
            overfit_gap: entry.overfit_gap,
        }
    }
}

#[pymethods]
impl ReevalEntry {
    /// A short repr naming the trial number and its two aggregates.
    fn __repr__(&self) -> String {
        format!(
            "<atune.ReevalEntry number={} tune_value={} test_value={} overfit_gap={}>",
            self.number, self.tune_value, self.test_value, self.overfit_gap
        )
    }
}

/// The held-out-seed re-evaluation report ([`Study.reevaluate`](crate::study)).
#[prelude::pyclass(name = "ReevalReport", frozen, module = "atune")]
pub(crate) struct ReevalReport {
    /// The study's single objective direction, `"minimize"` or `"maximize"`.
    #[pyo3(get)]
    direction: &'static str,
    /// The **test-seed-ranked** best trial's per-study number, or `None` if
    /// nothing was re-evaluated or every re-evaluation diverged.
    #[pyo3(get)]
    best: Option<u64>,
    /// One [`ReevalEntry`] per re-evaluated configuration, in tune-ranked order.
    entries: Py<PyList>,
}

impl ReevalReport {
    /// Builds the report from a core
    /// [`FinalReport`](atune_facade::study::FinalReport).
    pub(crate) fn try_new(py: Python<'_>, report: &FinalReport) -> PyResult<Self> {
        let direction = report.direction.as_str();
        let entries = PyList::empty(py);
        for entry in &report.entries {
            entries.append(Bound::new(py, ReevalEntry::new(entry))?)?;
        }
        Ok(Self {
            direction,
            best: report.best.map(TrialNumber::get),
            entries: entries.unbind(),
        })
    }
}

#[pymethods]
impl ReevalReport {
    /// One [`ReevalEntry`] per re-evaluated configuration, in tune-ranked order.
    #[getter]
    fn entries<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.entries.bind(py).clone()
    }

    /// A short repr naming the direction and test-ranked best.
    fn __repr__(&self) -> String {
        match self.best {
            Some(best) => format!(
                "<atune.ReevalReport direction={} best={best}>",
                self.direction
            ),
            None => format!(
                "<atune.ReevalReport direction={} best=None>",
                self.direction
            ),
        }
    }
}

/// One trial's place in the fork genealogy, an entry of [`Study.lineage`].
#[prelude::pyclass(name = "LineageNode", frozen, module = "atune")]
pub(crate) struct LineageNode {
    /// The trial's per-study number.
    #[pyo3(get)]
    number: u64,
    /// The **number** of the trial this one forked or restarted from, or
    /// `None` for a root.
    #[pyo3(get)]
    parent: Option<u64>,
    /// Whether this trial is a plain fork of another.
    #[pyo3(get)]
    is_fork: bool,
    /// Whether this trial is a restart child of another.
    #[pyo3(get)]
    is_restart: bool,
    /// The restart mode, `"fresh"` or `"shrink_perturb"`, or `None` for a
    /// trial that is not a restart child.
    #[pyo3(get)]
    restart: Option<&'static str>,
    /// The step of the checkpoint this trial started from, or `None` for a
    /// root, a fresh restart, a child that started without a checkpoint, or a
    /// trial recorded before fork steps were.
    #[pyo3(get)]
    fork_step: Option<u64>,
    /// The trial's single objective value, or `None` (multi-objective or
    /// unfinished).
    #[pyo3(get)]
    value: Option<f64>,
}

impl LineageNode {
    /// Wraps a core [`LineageEntry`](atune_facade::study::LineageEntry), with the
    /// parent [`TrialId`](atune_facade::id::TrialId) already resolved to a number.
    pub(crate) fn new(entry: &LineageEntry, parent_number: Option<u64>) -> Self {
        let origin = entry.origin;
        Self {
            number: entry.number.get(),
            parent: parent_number,
            is_fork: entry.is_fork(),
            is_restart: entry.is_restart(),
            restart: origin
                .and_then(|origin| origin.restart)
                .map(|restart| restart.mode.name()),
            fork_step: origin.and_then(|origin| origin.fork_step),
            value: entry.value,
        }
    }
}

#[pymethods]
impl LineageNode {
    /// A short repr naming the trial number and its parent.
    fn __repr__(&self) -> String {
        match self.parent {
            Some(parent) => format!("<atune.LineageNode number={} parent={parent}>", self.number),
            None => format!("<atune.LineageNode number={} parent=None>", self.number),
        }
    }
}

/// One trial's line of a [`ResourceLedger`], an entry of
/// [`Study.resource_ledger`](crate::study).
#[prelude::pyclass(name = "LedgerEntry", frozen, module = "atune")]
pub(crate) struct LedgerEntry {
    /// The trial's per-study number.
    #[pyo3(get)]
    number: u64,
    state: TrialState,
    /// The resource this trial trained itself and is charged for: its highest
    /// reported step less the step of the checkpoint it started from.
    #[pyo3(get)]
    trained: u64,
    /// The resource its lineage represents: its highest reported step, where
    /// its recipe ends (`0` before it reports).
    #[pyo3(get)]
    lineage: u64,
    /// The resource trained since initialization or the last restart.
    #[pyo3(get)]
    age: u64,
    /// Each stored evaluation stage (`"configuration"`, `"checkpoint"`,
    /// `"recipe"`) with its replicate count.
    #[pyo3(get)]
    evaluations: BTreeMap<&'static str, usize>,
}

#[pymethods]
impl LedgerEntry {
    /// The trial's state as a `TrialState` member: pruned, failed, and
    /// replaced members are charged like any other.
    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        enums::state_member(py, self.state)
    }

    /// A short repr naming the trial number and its three amounts.
    fn __repr__(&self) -> String {
        format!(
            "<atune.LedgerEntry number={} trained={} lineage={} age={}>",
            self.number, self.trained, self.lineage, self.age
        )
    }
}

/// The study's resource ledger ([`Study.resource_ledger`](crate::study)).
#[prelude::pyclass(name = "ResourceLedger", frozen, module = "atune")]
pub(crate) struct ResourceLedger {
    /// The resource unit every amount is in (`"steps"`, `"episodes"`,
    /// `"walltime_ms"`, or a custom name).
    #[pyo3(get)]
    unit: String,
    /// The study's total charge, the sum of every entry's `trained`: what the
    /// fidelity budget has consumed.
    #[pyo3(get)]
    total: u64,
    /// One [`LedgerEntry`] per trial, in trial-number order.
    entries: Py<PyList>,
}

impl ResourceLedger {
    /// Builds the ledger from a core
    /// [`ResourceLedger`](atune_facade::study::ResourceLedger).
    pub(crate) fn try_new(py: Python<'_>, ledger: &study::ResourceLedger) -> PyResult<Self> {
        let entries = PyList::empty(py);
        for entry in &ledger.trials {
            let evaluations: BTreeMap<&'static str, usize> = entry
                .evaluations
                .iter()
                .map(|evaluation| (evaluation.stage.name(), evaluation.replicates))
                .collect();
            entries.append(Bound::new(
                py,
                LedgerEntry {
                    number: entry.number.get(),
                    state: entry.state,
                    trained: entry.trained,
                    lineage: entry.lineage,
                    age: entry.age,
                    evaluations,
                },
            )?)?;
        }
        Ok(Self {
            unit: ledger.unit.label().to_owned(),
            total: ledger.total,
            entries: entries.unbind(),
        })
    }
}

#[pymethods]
impl ResourceLedger {
    /// One [`LedgerEntry`] per trial, in trial-number order.
    #[getter]
    fn trials<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.entries.bind(py).clone()
    }

    /// A short repr naming the unit and total.
    fn __repr__(&self) -> String {
        format!(
            "<atune.ResourceLedger unit={} total={}>",
            self.unit, self.total
        )
    }
}
