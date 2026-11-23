//! GP-EI — the in-house Gaussian-process sampler with the logEI mandate.
//!
//! GP-EI is the classical model-based optimizer: it fits a **Gaussian process**
//! to the trials seen so far and proposes the point that maximizes an
//! **acquisition function** over that posterior. Where [`Tpe`](crate::Tpe) models
//! a density ratio and [`Cmaes`](crate::cmaes::Cmaes) evolves a search
//! distribution, GP-EI models the objective *surface itself* — a posterior mean
//! and a calibrated posterior variance at every point — and trades exploitation
//! (low mean) against exploration (high variance) analytically.
//!
//! # Where it lives, and why
//!
//! The GP-EI sampler lives in the facade behind the `gp` feature, alongside
//! [`Cmaes`](crate::cmaes::Cmaes). Its Cholesky
//! factorization pulls [`faer`], the heaviest edge in the graph, so keeping GP-EI
//! here is what lets `atune_core` stay tiny and `wasm32`-green in **every**
//! feature combination — the wasm gate
//! (`cargo check -p atune_core --target wasm32-unknown-unknown
//! --no-default-features`) holds by construction rather than by inspection. All
//! `faer` use is isolated in the `linalg` submodule.
//!
//! # The Gaussian process, precisely
//!
//! Everything happens in the transform layer's **unit hypercube** `[0, 1]^d`
//! (as [`Cmaes`](crate::cmaes::Cmaes) and [`Dehb`](crate::Dehb) do): every
//! parameter — float, log-float, int, categorical, boolean — is mapped there
//! with [`Distribution::to_unit`], so **one Matérn kernel covers every kind**,
//! and the acquisition winner is mapped back with
//! [`Distribution::from_unit`], always landing on a legal support point.
//!
//! - **Kernel** — the Matérn-5/2 ([`Matern52`]) covariance
//!   `k(r) = σ_f²·(1 + √5·r/ℓ + 5r²/(3ℓ²))·exp(−√5·r/ℓ)` over the Euclidean
//!   distance `r = ‖x − x'‖` in unit space, with a single shared lengthscale `ℓ`
//!   (isotropic by default; per-dimension lengthscales are the opt-in
//!   [`GpEi::with_ard`]).
//! - **Heuristic hyperparameters (v1)** — no marginal-likelihood fitting (that is
//!   the separate MLE path, and the split is deliberate). The objective is
//!   **standardized** (subtract the mean, divide by the standard deviation) so the
//!   GP sees zero-mean unit-variance targets; the lengthscale `ℓ` is the **median
//!   pairwise distance** of the training inputs (the median heuristic, with the
//!   degenerate 0-/1-point and all-coincident cases guarded); the signal variance
//!   `σ_f²` is `1` (the variance of the standardized targets by construction); and
//!   the noise `σ_n²` is a small fixed `1e-6·σ_f²` jitter. Every step is a closed
//!   form, so the fit is **fully deterministic** — no optimizer, no seed.
//! - **Posterior** — form `K = k(X, X) + σ_n²·I`, take its Cholesky
//!   `K = L·Lᵀ` (increasing the jitter and retrying on a non-PD failure, the
//!   standard GP robustness step), and answer
//!   `μ(x*) = k(x*, X)·α` with `α = K⁻¹·y`, and
//!   `σ²(x*) = k(x*, x*) − vᵀv` with `v = L⁻¹·k(x*, X)`. The posterior mean is
//!   un-standardized back into the objective's own units.
//!
//! # logEI — the numerically-stable acquisition (the mandate)
//!
//! GP-EI maximizes **Log Expected Improvement**, not Expected Improvement, from
//! day one. `EI = σ·(φ(u) + u·Φ(u))` and its gradient underflow to **exactly
//! zero** for `u ≲ −10` — the low-improvement regions that dominate a real search
//! at scale — so a naive `ln(EI)` hands the acquisition optimizer `−∞` with no
//! gradient exactly where it needs one. The stable analytic form (Ament et al.
//! 2023, `BoTorch`'s default) computes `log EI = ln σ + log_h(u)` with a
//! three-branch `log_h` and an in-house [`erfcx`] (the one special function
//! neither `std` nor `libm` provides). See [`log_h`] for the branches and the
//! identities.
//!
//! # Acquisition optimization (deterministic)
//!
//! By default GP-EI runs the Optuna-style startup and acquisition search of
//! [`GpEi::with_optuna_search`] (see [below](self#model-depth-and-search)).
//! With that setting off — the earlier default — logEI is maximized over
//! `[0, 1]^d` by a **seeded** candidate search: a
//! [`ChaCha8Rng`] keyed on the trial's
//! [`sampler_seed`](atune_core::trial::TrialMeta::sampler_seed) (never ambient
//! entropy) draws a candidate set, the incumbent best point is
//! added, logEI is evaluated at each, and the winner is polished with a few
//! rounds of deterministic coordinate refinement. Below the GP's **warmup floor**
//! (too few trials to fit — <code>max([MIN_WARMUP], 2·d)</code> by default), the sampler
//! falls back to the space-filling quasi-random [`Qmc`](crate::Qmc) draw, exactly as
//! [`Tpe`](crate::Tpe) starts on random draws before its density model has data.
//!
//! # Determinism
//!
//! GP-EI is **stateless-by-recomputation**, like [`Tpe`](crate::Tpe): it keeps no
//! hidden mutable state, recomputes the whole GP from the
//! [`StudyView`](atune_core::study::StudyView)'s completed trials on every
//! decision, and [`state`](atune_core::sampler::Sampler::state) returns
//! `None`. It is therefore **history-dependent** — what it samples depends on
//! which trials have *completed* — so it does **not** get trial-number-indexed
//! determinism under parallelism (the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)). It gets
//!
//! - **single-worker + fixed seed → fully reproducible** (tested), and
//! - **parallel → replayable, not pre-determined**.
//!
//! The only randomness is the acquisition candidate set, and it is seeded from
//! the trial seed, so a resume reproduces it bit for bit. v1's heuristic
//! hyperparameters keep even the fit deterministic; the MLE fit must seed its
//! multi-start the same way.
//!
//! # Single-objective, and the mixed-space stance
//!
//! Expected Improvement is a scalar acquisition, so GP-EI targets a
//! **single-objective** study; by default a multi-objective study (or a
//! define-by-run study with no declared space, or a study still under its warmup
//! floor) falls back to the [`Qmc`](crate::Qmc) draw rather than pretending EI is defined
//! ([`GpEi::with_multi_objective`] models it instead). Unlike
//! [`Cmaes`](crate::cmaes::Cmaes), GP-EI drives **every** parameter kind through
//! the one unit-space kernel; a categorical or integer axis is modeled as its
//! unit encoding and the winner snapped back through
//! [`from_unit`](atune_core::space::Distribution::from_unit), which is a coarse but honest v1
//! (the opt-in [`GpEi::with_mixed_space`] is the kind-aware treatment).
//!
//! # Model depth and search
//!
//! Five model-depth settings and one acquisition-search setting follow
//! Optuna's `GPSampler` (`optuna/samplers/_gp/sampler.py`, `optuna/_gp/`).
//! The acquisition search, [`GpEi::with_optuna_search`], is **on by default**,
//! promoted after paired benchmark-suite runs showed it losing no problem to
//! the earlier default; `with_optuna_search(false)` restores the earlier
//! default's search and seeded output bit for bit. The model-depth settings
//! are each **off by default** (ARD lost problems against the promoted
//! search, so it stays opt-in):
//!
//! - [`GpEi::with_ard`] — one lengthscale per dimension ([`ArdMatern52`]),
//!   fitted by marginal likelihood plus Optuna's prior ([`Gp::try_new_with_map`]).
//! - [`GpEi::with_constraints`] — one GP per recorded constraint and
//!   `log EI + Σ ln P[c_j ≤ 0]` against the best feasible trial (`LogCEI`).
//! - [`GpEi::with_pending_points`] — running trials conditioned on at their
//!   posterior mean, the kriging believer ([`Gp::condition_on_pending`]); a
//!   feasible believed value counts as observed for the incumbent or front.
//! - [`GpEi::with_mixed_space`] — the Hamming distance on categorical axes,
//!   snapped candidates and an exhaustive search over small discrete axes
//!   (`optim_mixed.py`).
//! - [`GpEi::with_multi_objective`] — one GP per objective and log expected
//!   hypervolume improvement (`LogEHVI`).
//! - [`GpEi::with_optuna_search`] (on by default) — ten independent startup
//!   trials followed by 2048 seeded Sobol candidates and up to ten bounded
//!   quasi-Newton starts.
//!
//! The settings compose, and a model-depth setting with nothing to act on (no
//! constraint recorded, nothing running, one objective) reproduces the
//! proposal without it bit for bit.
//!
//! [`Distribution::to_unit`]: atune_core::space::Distribution::to_unit
//! [`Distribution::from_unit`]: atune_core::space::Distribution::from_unit
//! [`from_unit`]: atune_core::space::Distribution::from_unit
//! [`ChaCha8Rng`]: rand_chacha::ChaCha8Rng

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
pub use model::{Gp, MAX_TRAIN, Posterior};
pub(crate) use model::{NOISE_FRACTION, SIGNAL_VARIANCE};
#[cfg(feature = "pb2")]
pub(crate) use model::{Standardized, finite_targets_frame, standardize_labeled};
#[cfg(any(test, feature = "pb2"))]
pub(crate) use model::{heuristic_lengthscale, posterior_weights};

#[cfg(test)]
use atune_core::error::Error;
use atune_core::error::Result;
#[cfg(test)]
use kernel::Matern52 as Kernel;

#[cfg(test)]
mod depth_tests;
#[cfg(test)]
mod tests;
