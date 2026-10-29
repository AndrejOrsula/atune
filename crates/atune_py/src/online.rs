//! Python bindings for the storage-free online tuner.

use atune_facade::online::{
    DEFAULT_EXPLORATION, DEFAULT_PERTURB_DOWN, DEFAULT_PERTURB_UP, DEFAULT_WINDOW,
};
use atune_facade::study::Direction;
use atune_facade::{Mabc as CoreMabc, OnlineTuner as CoreOnlineTuner, PbtLite as CorePbtLite};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::enums;
use crate::errors::{self, AtuneError};
use crate::state_blob;

/// The clustered sliding-window UCB policy for `OnlineTuner`.
#[pyclass(module = "atune")]
pub(crate) struct Mabc {
    inner: CoreMabc,
}

#[pymethods]
impl Mabc {
    #[new]
    #[pyo3(signature = (window=DEFAULT_WINDOW, exploration=DEFAULT_EXPLORATION))]
    fn new(window: u32, exploration: f64) -> Self {
        Self {
            inner: CoreMabc::new_with_ucb(window).exploration(exploration),
        }
    }
}

/// The deterministic scalar-perturbation policy for `OnlineTuner`.
#[pyclass(module = "atune")]
pub(crate) struct PbtLite {
    inner: CorePbtLite,
}

#[pymethods]
impl PbtLite {
    #[new]
    #[pyo3(signature = (period, down=DEFAULT_PERTURB_DOWN, up=DEFAULT_PERTURB_UP))]
    fn new(period: u32, down: f64, up: f64) -> Self {
        Self {
            inner: CorePbtLite::new(period).factors(down, up),
        }
    }
}

/// Storage-free, deterministic tuning of clustered numeric choices.
///
/// `clusters` maps names to candidate float values; its insertion order is the
/// cluster order returned by `suggest`. `policy` accepts `Mabc` or `PbtLite`.
/// Use `suggest()` and then `observe(round_return)` once per round. The callback-
/// driven `drive_round` and RNG-object `round_rng` methods have no Python
/// counterpart and are intentionally not bound.
#[pyclass(module = "atune")]
pub(crate) struct OnlineTuner {
    inner: CoreOnlineTuner,
}

#[pymethods]
impl OnlineTuner {
    #[new]
    #[pyo3(signature = (clusters, *, direction="maximize", seed=0, policy=None, flush_every=None))]
    fn try_new(
        clusters: &Bound<'_, PyAny>,
        direction: &str,
        seed: u64,
        policy: Option<&Bound<'_, PyAny>>,
        flush_every: Option<u64>,
    ) -> PyResult<Self> {
        build_tuner(clusters, direction, seed, policy, flush_every)
    }

    /// Returns an owned dictionary of the next round's values in cluster order.
    fn suggest<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let choice = self.inner.suggest();
        let dict = PyDict::new(py);
        for (name, value) in &choice {
            dict.set_item(name, value)?;
        }
        Ok(dict)
    }

    /// Credits a round's return to the values from the latest `suggest()`.
    fn observe(&mut self, round_return: f64) {
        self.inner.observe(round_return);
    }

    /// The number of rounds observed so far.
    #[getter]
    fn rounds(&self) -> u64 {
        self.inner.rounds()
    }

    /// The number of clusters this tuner manages.
    #[getter]
    fn clusters(&self) -> usize {
        self.inner.clusters()
    }

    /// The optimization direction, as a `StudyDirection` member.
    #[getter]
    fn direction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        enums::direction_member(py, self.inner.direction())
    }

    /// `True` when the round just observed lands on a flush-interval boundary,
    /// the cue to `snapshot()` the tuner. Always `False` without `flush_every`.
    #[getter]
    fn is_flush_boundary(&self) -> bool {
        self.inner.is_flush_boundary()
    }

    /// Compact UTF-8 JSON bytes of the Rust `StateBlob`, including kind/version.
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        state_blob::encode(
            py,
            &self.inner.snapshot().map_err(errors::err_to_py)?,
            "online",
        )
    }

    /// Restores a snapshot into a tuner with the same clusters and policy.
    ///
    /// The snapshot's direction, seed, flush interval and progress replace
    /// this tuner's own. Invalid, foreign or mismatched bytes raise
    /// `AtuneError` and leave the tuner unchanged.
    fn restore(&mut self, snapshot: &Bound<'_, PyBytes>) -> PyResult<()> {
        self.inner
            .restore(&state_blob::decode(snapshot, "online")?)
            .map_err(errors::err_to_py)
    }
}

fn build_tuner(
    clusters: &Bound<'_, PyAny>,
    direction: &str,
    seed: u64,
    policy: Option<&Bound<'_, PyAny>>,
    flush_every: Option<u64>,
) -> PyResult<OnlineTuner> {
    let mut builder = CoreOnlineTuner::builder()
        .seed(seed)
        .direction(parse_direction(direction)?);
    let entries = clusters.call_method0("items")?.try_iter()?;
    for entry in entries {
        let (name, values) = entry?.extract::<(String, Vec<f64>)>()?;
        builder = builder.cluster(name, &values);
    }
    if let Some(policy) = policy {
        if let Ok(mabc) = policy.extract::<PyRef<'_, Mabc>>() {
            builder = builder.policy(mabc.inner);
        } else if let Ok(pbt_lite) = policy.extract::<PyRef<'_, PbtLite>>() {
            builder = builder.policy(pbt_lite.inner);
        } else {
            return Err(AtuneError::new_err(
                "policy must be an atune.Mabc or atune.PbtLite",
            ));
        }
    }
    if let Some(interval) = flush_every {
        builder = builder.flush_every(interval);
    }
    Ok(OnlineTuner {
        inner: builder.build().map_err(errors::err_to_py)?,
    })
}

fn parse_direction(direction: &str) -> PyResult<Direction> {
    match direction {
        "maximize" => Ok(Direction::Maximize),
        "minimize" => Ok(Direction::Minimize),
        other => Err(AtuneError::new_err(format!(
            "unknown direction {other:?}: expected \"minimize\" or \"maximize\""
        ))),
    }
}
