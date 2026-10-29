//! The extended acquisition path of [`GpEi`](super::GpEi): the Optuna-style search (on by
//! default), ARD and mixed-space models, constrained, pending-aware and
//! multi-objective acquisitions.
//!
//! [`GpEi::sample_relative`](atune_core::sampler::Sampler::sample_relative)
//! routes here when any of these settings is on, which includes the default
//! configuration; the parent module's path serves the configuration with
//! every setting off. Every piece follows Optuna's `GPSampler`
//! (`optuna/samplers/_gp/sampler.py`, `optuna/_gp/acqf.py`,
//! `optuna/_gp/optim_mixed.py`):
//!
//! - **Constraints** (`LogCEI`): one GP per recorded constraint, and the
//!   acquisition is `log EI + Σ_j ln P[c_j(x) ≤ 0]`, assuming independence
//!   (Gardner et al. 2014, *Bayesian Optimization with Inequality Constraints*).
//!   The incumbent is the best **feasible** observation; with none, the EI term
//!   is dropped and only the feasibility terms drive the search, as Optuna does.
//! - **Pending points**: running trials are conditioned on at their posterior
//!   mean — the **kriging believer** of Ginsbourger et al. 2010, *Kriging Is
//!   Well-Suited to Parallelize Optimization*, which Optuna uses for its
//!   constraint and `LogEHVI` acquisitions — so the variance, and with it the
//!   acquisition, collapses where a sibling is already evaluating. The incumbent
//!   stays the best real observation.
//! - **Multi-objective** (`LogEHVI`): one GP per objective and the log expected
//!   hypervolume improvement of [`ehvi`](super::ehvi).
//! - **Mixed space** (`optim_mixed.py`): categorical axes use the Hamming
//!   distance in the kernel; candidates are snapped to legal values; and the
//!   local search tries every choice of a categorical axis, or of a discrete axis
//!   with at most 16 values, instead of a continuous step.
// Design provenance: the determinism contract — `docs/concepts/determinism.md`.

mod extended_path;
mod search;

#[cfg(test)]
pub(super) use extended_path::Axes;
pub use extended_path::MAX_PENDING;
#[cfg(test)]
pub(super) use search::{optuna_candidates, optuna_start_indices};
