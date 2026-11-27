//! # Gaussian-process sampler
//!
//! The `gp` feature adds GP-EI, which models the objective in unit space with a
//! Matérn-5/2 kernel and maximizes analytic log expected improvement (Ament et
//! al. 2023). [`faer`] provides Cholesky factorization.
//!
//! By default, the fit standardizes targets, uses a median-distance lengthscale,
//! signal variance `1`, and observation noise `1e-6` times the signal variance.
//! Failed Cholesky factorization retries with extra diagonal jitter, separate
//! from observation noise. The model refits completed trials at each decision.
//! Fixed-seed single-worker runs are reproducible; parallel runs are replayable.
//!
//! With fewer than `max(MIN_WARMUP, 2 × dimensions)` completed trials, multiple
//! objectives, or an unfit model, it falls back to [`Qmc`](crate::Qmc).
//!
//! <a id="where-it-lives-and-why"></a>
//! <a id="the-gaussian-process-precisely"></a>
//! <a id="logei--the-numerically-stable-acquisition-the-mandate"></a>
//! <a id="acquisition-optimization-deterministic"></a>
//!
//! # Options
//!
//! [`GpEi::with_ard`], [`GpEi::with_constraints`],
//! [`GpEi::with_pending_points`], [`GpEi::with_mixed_space`], and
//! [`GpEi::with_multi_objective`] are opt-in. The Optuna candidate search is
//! enabled by default; [`GpEi::with_optuna_search`] can disable it and restore
//! the earlier seeded candidate search. See each method for details.
//!
//! <a id="single-objective-and-the-mixed-space-stance"></a>
//! <a id="model-depth-and-search"></a>
//!
//! # Determinism
//!
//! The fit is deterministic by default, and candidate generation uses the trial
//! seed. See the
//! [determinism contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/).

mod acquisition;
mod ard;
mod ehvi;
mod kernel;
// `pub(crate)` (not `pub`) so the sibling `pb2` facade scheduler can reuse the
// `faer` Cholesky (`factor`/`solve`/`solve_lower`/`log_det`) for its own
// time-varying GP without re-implementing it — the public API is unchanged.
mod gp_ei;
pub(crate) mod linalg;
mod logei;
mod mle;
mod model;
mod sampler;

pub use acquisition::MAX_PENDING;
use gp_ei::{
    ACQ_STREAM, DEPTH_ARD, DEPTH_CONSTRAINTS, DEPTH_MIXED, DEPTH_MULTI, DEPTH_OPTUNA_SEARCH,
    DEPTH_PENDING, INITIAL_REFINE_STEP,
};
pub use gp_ei::{
    DEFAULT_CANDIDATES, DEFAULT_REFINEMENT_ROUNDS, GpEi, MAX_CANDIDATES, MAX_REFINEMENT_ROUNDS,
    MIN_WARMUP, OPTUNA_CANDIDATES, OPTUNA_LOCAL_STARTS, OPTUNA_STARTUP_TRIALS,
};
pub use kernel::{
    ArdMatern52, Matern52, SQRT5, euclidean_distance, matern52, matern52_dlengthscale,
    matern52_squared,
};
pub use logei::{
    ASYMPTOTIC_THRESHOLD, HALF_LN_2PI, HALF_LN_PI_2, NEG_INV_SQRT_EPS, erfcx, log_ei, log_h,
    log_std_normal_cdf, log_std_normal_pdf, log1mexp, std_normal_cdf,
};
pub use mle::HyperFit;
use model::GpKernel;
#[cfg(any(test, feature = "pb2"))]
pub(crate) use model::heuristic_lengthscale;
pub use model::{Gp, MAX_TRAIN, Posterior};
pub(crate) use model::{NOISE_FRACTION, SIGNAL_VARIANCE};
#[cfg(feature = "pb2")]
pub(crate) use model::{
    Standardized, finite_targets_frame, posterior_weights, standardize_labeled,
};

#[cfg(test)]
use atune_core::error::Error;
use atune_core::error::Result;
#[cfg(test)]
use kernel::Matern52 as Kernel;

#[cfg(test)]
mod depth_tests;
#[cfg(test)]
mod tests;
