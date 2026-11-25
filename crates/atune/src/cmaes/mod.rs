//! # CMA-ES sampler
//!
//! An in-house covariance-adapting sampler enabled by the `cmaes` feature. It
//! evolves a Gaussian search distribution in unit space; [`faer`] supplies the
//! covariance eigendecomposition. The standard formulation follows Hansen's
//! *The CMA Evolution Strategy: A Tutorial* (2016).
//!
//! <a id="where-it-lives-and-why"></a>
//!
//! ## Search space
//!
//! By default, CMA-ES drives only unstepped
//! [`Distribution::Float`](crate::Distribution::Float) axes with finite bounds,
//! `high > low`, and a finite span `high - low`.
//! A float with finite bounds but overflowing span, such as `[-1e308, 1e308]`,
//! is sampled independently. [`Cmaes::driven`] reports which axes it drives.
//! [`Cmaes::with_margin`] can also drive integer and stepped-float axes.
//! Categorical, boolean and degenerate axes use independent draws.
//!
//! A declared, non-empty space with no supported driven axis is rejected with
//! [`Error::Sampler`]. A define-by-run study with no declared space is valid:
//! each suggested parameter uses an independent draw until a relative space is
//! known. See [`Tpe`](crate::Tpe) and [`Dehb`](crate::Dehb) for other
//! history-dependent samplers.
//!
//! <a id="mixed-spaces-cma-es-drives-the-continuous-dimensions-and-says-so"></a>
//! <a id="the-algorithm-precisely"></a>
//! <a id="population-and-weights"></a>
//! <a id="ask--drawing-an-offspring"></a>
//! <a id="tell--the-generation-update"></a>
//! <a id="lazy-eigendecomposition"></a>
//! <a id="degeneracy-is-repaired-or-reported-never-a-panic-and-never-a-nan"></a>
//!
//! # Opt-in settings
//!
//! Optuna initialization is enabled by default; [`Cmaes::with_active`],
//! [`Cmaes::with_separable`], [`Cmaes::with_margin`], and
//! [`Cmaes::with_warm_start`] are disabled. Margin and warm start cannot be
//! combined with separable mode. Search-affecting options are validated when
//! restoring state. See each method for algorithm details and errors.
//!
//! ## State and determinism
//!
//! Covariance, evolution paths, generation, and in-flight offspring are
//! persisted through the sampler state seam. Fixed-seed single-worker runs are
//! reproducible; parallel runs are replayable, not predetermined, and may
//! discard offspring that cross a generation boundary.
//!
//! <a id="state-the-acceptance-test-for-the-state-seam"></a>
//! <a id="determinism"></a>
//!
//! ## Resume behavior
//!
//! A restore at a trial boundary continues the same search. Tearing down after
//! ask but before tell loses that in-flight offspring; its result is ignored
//! after resume, and a replacement offspring fills the generation.
//!
//! <a id="where-a-resume-is-exact-and-where-it-is-not"></a>

mod helpers;
mod linalg;
mod margin;
mod sampler;
mod settings;
mod state;
mod update;
mod warm_start;

#[cfg(doc)]
use atune_core::error::Error;
#[cfg(doc)]
use atune_core::sampler::{Random, Sampler};
#[cfg(doc)]
use rand_chacha::ChaCha8Rng;

pub use helpers::box_muller;
pub use sampler::Cmaes;
pub use settings::{
    DEFAULT_INITIAL_SIGMA, MAX_DIMENSION, MAX_POPULATION, MIN_POPULATION, WARM_START_ALPHA,
    WARM_START_GAMMA, default_population_size,
};

pub(crate) use helpers::is_continuous;
#[cfg(test)]
use helpers::standard_normals;
#[cfg(test)]
use sampler::{STATE_KIND, STATE_VERSION};
#[cfg(test)]
use settings::{Config, Settings};
#[cfg(test)]
use state::MAX_PENDING;
use state::{ACTIVE_EPS, CmaesState, Constants, SIGMA_MAX, SIGMA_MIN};

#[cfg(test)]
mod optin_tests;
#[cfg(test)]
mod tests;
