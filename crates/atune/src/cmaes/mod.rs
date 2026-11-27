//! # CMA-ES sampler
//!
//! The `cmaes` feature adds a sampler that adapts a Gaussian search distribution
//! in unit space. It follows Hansen's *The CMA Evolution Strategy: A Tutorial*
//! (2016) and uses [`faer`] for covariance eigendecomposition.
//!
//! <a id="where-it-lives-and-why"></a>
//!
//! ## Search space
//!
//! By default, CMA-ES adapts only unstepped
//! [`Distribution::Float`](crate::Distribution::Float) axes with finite bounds,
//! `high > low`, and a finite span `high - low`.
//! A float with finite bounds but an overflowing span, such as `[-1e308,
//! 1e308]`, is sampled independently. Use [`Cmaes::driven`] to inspect the
//! adapted axes. [`Cmaes::with_margin`] also enables adaptation of integer and
//! stepped-float axes. Categorical, boolean, and degenerate axes use independent
//! draws.
//!
//! A declared non-empty space must contain at least one supported adapted axis;
//! otherwise construction returns [`Error::Sampler`]. A define-by-run study
//! without a declared space is allowed. Suggested parameters use independent
//! draws until a relative space is available. Other history-dependent choices
//! include [`Tpe`](crate::Tpe) and [`Dehb`](crate::Dehb).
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
//! Optuna initialization is enabled by default. Active mode through
//! [`Cmaes::with_active`], separable mode through
//! [`Cmaes::with_separable`], margin through [`Cmaes::with_margin`], and warm
//! start through [`Cmaes::with_warm_start`] are opt-in. Margin and warm start
//! cannot be used with separable mode. Search-affecting options are checked when
//! state is restored; each method documents its behavior and errors.
//!
//! ## State and determinism
//!
//! The sampler state stores the covariance, evolution paths, generation, and
//! pending offspring. Fixed-seed single-worker runs are reproducible. Parallel
//! runs are replayable, but their trajectories are not predetermined; offspring
//! that cross a generation boundary may be discarded.
//!
//! <a id="state-the-acceptance-test-for-the-state-seam"></a>
//! <a id="determinism"></a>
//!
//! ## Resume behavior
//!
//! Restoring at a trial boundary continues the same search. If a process stops
//! after ask and before tell, that offspring is lost. Its result is ignored if it
//! arrives after resume, and a replacement fills the generation.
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
