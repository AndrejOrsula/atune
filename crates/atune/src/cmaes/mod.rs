//! CMA-ES — the Covariance Matrix Adaptation Evolution Strategy, in-house, on
//! [`faer`].
//!
//! CMA-ES is the reference continuous black-box optimizer: it maintains a
//! multivariate normal search distribution `N(m, σ²C)` and, generation by
//! generation, moves its mean toward the better offspring while *learning the
//! shape of the landscape* into the covariance `C`. That last part is what
//! separates it from every earlier, stateless `atune` sampler: `C` and the two
//! evolution paths are **accumulated history that cannot be recomputed from the
//! trial record**. Which is precisely why this sampler is the acceptance test
//! for the sampler state seam — if `state`/`restore_state` were subtly wrong, CMA-ES
//! would keep running and silently search a different landscape after a reopen.
//! The acceptance test in `tests/cmaes_state_seam.rs` pins that it does not,
//! over both `MemStorage` and `JournalStorage`.
//!
//! The implementation is our own (in-house everything). The cloned `cmaes`
//! crate under `references/` and Hansen's tutorial were read for the standard
//! formulation; no code was copied and nothing depends on them.
//!
//! # Where it lives, and why
//!
//! In the **facade**, behind the `cmaes` feature — not in `atune_core`.
//! `atune_core` keeps a small, browser-compatible dependency set, while
//! heavy optional pieces such as `gp` and `cmaes` live behind facade features
//! because they pull `faer`. Putting CMA-ES
//! here means `atune_core` never gains a `faer` edge in any feature
//! combination, so the wasm gate
//! (`cargo check -p atune_core --target wasm32-unknown-unknown
//! --no-default-features`) stays green *by construction* rather than by
//! inspection. The sampler needs nothing from core that is not already public:
//! it is an ordinary [`Sampler`] implementation, which is the point of the seam.
//!
//! # The algorithm, precisely
//!
//! Everything happens in the transform layer's **unit hypercube** `[0, 1]^d`
//! (as [`Dehb`](crate::Dehb) does), so one implementation covers every
//! distribution kind and
//! [`from_unit`](atune_core::space::Distribution::from_unit) always lands on a
//! legal support point. Constants follow Hansen, *The CMA Evolution Strategy: A
//! Tutorial* (2016), Table 1 — the formulation the reference implementation
//! also uses.
//!
//! Write `d` for the number of CMA-ES-driven dimensions and `g` for the
//! generation counter.
//!
//! ## Population and weights
//!
//! - `λ = 4 + ⌊3 ln d⌋` offspring per generation ([`default_population_size`]),
//!   overridable with [`Cmaes::with_population_size`].
//! - `μ = ⌊λ/2⌋` parents.
//! - log-decreasing recombination weights `w'ᵢ = ln((λ+1)/2) − ln i`
//!   (`i = 1…μ`), normalized so `Σ wᵢ = 1`.
//! - the variance-effective selection mass `μ_eff = (Σ wᵢ)² / Σ wᵢ² = 1 / Σ wᵢ²`.
//!
//! By default only the **positive** half of the weight vector is used: this is
//! textbook CMA-ES, not active (aCMA) CMA-ES. Negative weights, with the
//! positive-definiteness rescaling of the non-selected steps, are the opt-in
//! [`Cmaes::with_active`] (see [Opt-in settings](#opt-in-settings)).
//!
//! ## ask — drawing an offspring
//!
//! `x_k = m + σ · B · D · z_k`, `z_k ~ N(0, I)`, where `B` (orthonormal
//! eigenvectors) and `D` (square roots of the eigenvalues) come from the
//! symmetric eigendecomposition `C = B D² Bᵀ` — the one place `faer` is used,
//! and the reason it is a dependency at all. `z_k` is drawn from a
//! [`ChaCha8Rng`] seeded from the trial's
//! [`sampler_seed`](atune_core::trial::TrialMeta::sampler_seed) (never ambient
//! entropy) through the Box–Muller transform in [`box_muller`].
//!
//! The offspring is then **clamped** into `[0, 1]^d`, and it is the clamped
//! point that is both evaluated and fed back into the update. This is the
//! projection (repair) treatment of the box constraint, and it has one property
//! worth stating: with `c_m = 1` and `Σ wᵢ = 1` the new mean is
//! `Σ wᵢ xᵢ` — a convex combination of in-box points — so **the mean provably
//! never leaves the box**. Its known cost is that an optimum sitting exactly on
//! a bound is approached with a step size that clamping keeps shrinking; a
//! boundary *penalty* (Hansen's recommendation for high-precision boundary
//! optima) would fix that and is not implemented here.
//!
//! ## tell — the generation update
//!
//! When `λ` offspring of the current generation have reported a usable,
//! **finite** objective, they are ranked (direction-aware: a maximizing study's
//! values are negated into losses) and the state advances. With
//! `yᵢ = (xᵢ − m)/σ` for the ranked offspring and `y_w = Σ_{i<μ} wᵢ yᵢ`:
//!
//! | Quantity | Update |
//! |---|---|
//! | mean | `m ← m + c_m·σ·y_w` (`c_m = 1`) |
//! | step-size path | `p_σ ← (1−c_σ)·p_σ + √(c_σ(2−c_σ)μ_eff) · C^(−1/2) · y_w` |
//! | Heaviside | `h_σ = 1` iff `‖p_σ‖ / √(1−(1−c_σ)^(2(g+1))) < (1.4 + 2/(d+1))·χ_d` |
//! | covariance path | `p_c ← (1−c_c)·p_c + h_σ·√(c_c(2−c_c)μ_eff) · y_w` |
//! | covariance | `C ← (1 + c₁·δ_h − c₁ − c_μ)·C + c₁·p_c p_cᵀ + c_μ·Σ wᵢ yᵢ yᵢᵀ`, `δ_h = (1−h_σ)c_c(2−c_c)` |
//! | step size | `σ ← σ · exp((c_σ/d_σ)(‖p_σ‖/χ_d − 1))` — cumulative step-size adaptation |
//!
//! with the learning rates
//!
//! | Constant | Value | Role |
//! |---|---|---|
//! | `c_σ` | `(μ_eff + 2)/(d + μ_eff + 5)` | step-size path cumulation |
//! | `d_σ` | `1 + c_σ + 2·max(0, √((μ_eff−1)/(d+1)) − 1)` | step-size damping |
//! | `c_c` | `(4 + μ_eff/d)/(d + 4 + 2μ_eff/d)` | covariance path cumulation |
//! | `c₁` | `2/((d + 1.3)² + μ_eff)` | rank-one learning rate |
//! | `c_μ` | `min(1 − c₁, 2(μ_eff − 2 + 1/μ_eff)/((d+2)² + μ_eff))` | rank-μ learning rate |
//! | `χ_d` | `√d·(1 − 1/(4d) + 1/(21d²))` | `E‖N(0, I)‖` |
//!
//! The Heaviside step `h_σ` is what stops a large `‖p_σ‖` (the distribution is
//! travelling, not converging) from also inflating `C` along the travel
//! direction; `δ_h` restores the lost variance so `C`'s trace stays consistent.
//!
//! ## Lazy eigendecomposition
//!
//! Decomposing every generation costs `O(d³)` for an update that is `O(d²)`, so
//! the decomposition is postponed for
//! `max(1, ⌊1/(10·d·(c₁ + c_μ))⌋)` generations — Hansen's `O(n²)` amortization
//! rule. `B`, `D` and `C^(−1/2)` therefore describe a slightly *stale* `C`,
//! which is exactly what the standard formulation prescribes; the state blob
//! carries `B` and `D` alongside `C` so that a reopen inherits the same
//! staleness rather than silently re-synchronising (`CmaesState`).
//!
//! Measured, and worth stating rather than implying: at the **default** `λ` the
//! rule evaluates to `1` for every dimension this sampler admits — `μ_eff`
//! grows with `λ = 4 + ⌊3 ln d⌋` fast enough to keep `10·d·(c₁+c_μ) > 1` all the
//! way to [`MAX_DIMENSION`] — so in practice the decomposition happens every
//! generation and the laziness buys nothing at these sizes. It does bite where
//! the formula says it should (a large space searched with the smallest
//! population). The rule is implemented rather than hard-coded to `1` because
//! it is the standard formulation and because the dimension cap is a policy,
//! not a law.
//!
//! ## Degeneracy is repaired or reported, never a panic and never a `NaN`
//!
//! `C` is symmetrized before every decomposition; the spectrum is floored at
//! `λ_max / MAX_CONDITION` (see the `linalg` submodule) so `C` stays positive
//! definite and `C^(−1/2)` stays bounded, and the floored spectrum is written
//! back into `C` so the two never disagree. If it cannot be trusted at all
//! (non-convergence, a collapsed spectrum), the covariance is **reset to the
//! identity** — mean, step size and generation counter kept — and
//! [`Cmaes::covariance_resets`] counts it, so the recovery is observable rather
//! than silent. Every mutation ends in `CmaesState::sanitize`, which is what
//! makes "nothing non-finite ever reaches the state blob" a structural
//! invariant rather than a hope.
//!
//! # Mixed spaces: CMA-ES drives the continuous dimensions, and says so
//!
//! CMA-ES adapts the covariance of a *continuous* Gaussian. On a coordinate
//! whose mapping to the declared support is a step function — a categorical, a
//! boolean, an integer, a stepped float — the objective is piecewise constant,
//! the ranking carries no information along that axis, and the textbook remedy
//! is a different algorithm (CMA-ES *with margin*, Hamano et al. 2022), which
//! is the opt-in [`Cmaes::with_margin`]. By default:
//!
//! - **driven by CMA-ES**: [`Distribution::Float`] with `step: None`,
//!   `high > low` and a **finite span** `high − low`, log-scaled or not. The log
//!   case is genuinely continuous — `from_unit` is a smooth bijection onto the
//!   support — so it rides the same unit coordinate as any other.
//! - **drawn independently**: everything else — `Cat`, `Bool`, `Int` (including
//!   log and stepped), stepped `Float`, the degenerate `low == high` float, and
//!   the float whose span overflows to `+∞` (`float(-1e308, 1e308)`), whose
//!   `from_unit` is a constant with a `NaN` at `u = 0` rather than a continuous
//!   map.
//!   These use the built-in [`Random`] draw keyed on `(sampler seed, parameter
//!   name)`, the same fallback [`Tpe`](crate::Tpe) and [`Dehb`](crate::Dehb)
//!   use for a parameter they do not model.
//!
//! Nothing pretends a categorical is continuous. [`Cmaes::driven`] reports
//! exactly which parameters the covariance covers, so the split is inspectable
//! and not a matter of reading this paragraph.
//!
//! A declared space with **no** continuous dimension is refused
//! ([`Error::Sampler`]) instead of quietly degenerating into random search
//! under a name that says CMA-ES. A **define-by-run** study (no declared space
//! at all) is a different case and is not an error: the sampler cannot know the
//! space before it is asked, so — exactly as [`Dehb`](crate::Dehb) does — the
//! relative space is empty and every parameter goes through
//! [`sample_independent`](Sampler::sample_independent)'s uniform draw.
//!
//! # Opt-in settings
//!
//! Five settings mirror Optuna's `CmaEsSampler` options and its rules for
//! combining them. Optuna initialization is **on by default**, promoted after
//! paired benchmark-suite runs showed it losing no problem to the earlier
//! default; the other four are **off by default**. A sampler built with
//! `Cmaes::new().with_optuna_init(false)` samples exactly what the earlier
//! default did and writes and restores the same version-1 state blob:
//!
//! | Setting | Algorithm | Optuna counterpart |
//! |---|---|---|
//! | [`with_active`](Cmaes::with_active) | active covariance update with negative weights (Jastrebski & Arnold 2006; Hansen 2016, eqs. 46–53) | the `cmaes` package's default weights |
//! | [`with_separable`](Cmaes::with_separable) | sep-CMA-ES, a diagonal covariance (Ros & Hansen 2008) | `use_separable_cma=True` |
//! | [`with_margin`](Cmaes::with_margin) | CMA-ES with margin for integer and stepped axes (Hamano et al. 2022) | `with_margin=True` |
//! | [`with_warm_start`](Cmaes::with_warm_start) | WS-CMA-ES initialization from source trials (Nomura et al. 2021) | `source_trials=...` |
//! | [`with_optuna_init`](Cmaes::with_optuna_init) (on by default) | Optuna's `σ₀ = 1/6`, one independent startup trial, and `SepCMA` bounded resampling | `CmaEsSampler` defaults |
//!
//! Margin and warm start cannot be combined with separable mode, as in
//! Optuna; asking for either combination is an [`Error::Sampler`] from the
//! builder, never a panic. Active weights combine with every other setting.
//!
//! - **Active.** The weight vector is extended to all `λ` offspring
//!   (Hansen 2016, eq. 53): `w'ᵢ = ln((λ+1)/2) − ln i` for `i = 1…λ`; the
//!   positive half is normalized exactly as above (so the mean, both paths and
//!   `σ` are unchanged), and the negative half is scaled to sum to
//!   `−min(1 + c₁/c_μ, 1 + 2μ⁻_eff/(μ_eff + 2), (1 − c₁ − c_μ)/(d·c_μ))`. The
//!   active `c_μ` is capped at `1 − c₁ − 1e-8`, as in `_cma.py`; the `1e-8`
//!   reserve prevents a zero positive-definiteness bound at large populations.
//!   covariance update becomes
//!   `C ← (1 + c₁δ_h − c₁ − c_μΣⱼwⱼ)·C + c₁·p_c p_cᵀ + c_μ·Σᵢ w°ᵢ yᵢyᵢᵀ` with
//!   `w°ᵢ = wᵢ·d/‖C^(−1/2)yᵢ‖²` for the negative weights — the rescaling that,
//!   with the third bound, keeps `C` positive definite.
//! - **Separable.** Only the diagonal of `C` is learned: off-diagonal terms of
//!   the rank-one and rank-μ updates are dropped, `B = I` and `D = √diag(C)`,
//!   and the `O(d³)` eigendecomposition becomes an `O(d)` square root every
//!   generation. Because the model has `d` instead of `d(d+1)/2` free
//!   parameters, `c₁` uses the reference rank-one rate and `c_μ_full` is
//!   multiplied by `(d + 2)/3` (Ros & Hansen 2008); at `d = 1` the factor is
//!   `1` and the two modes coincide. [`MAX_DIMENSION`] still applies, because
//!   the state blob keeps the full matrix layout. With [`Cmaes::with_optuna_init`],
//!   the `h_σ` correction follows `SepCMA`'s increment-before-check generation
//!   index; the historical default path is unchanged.
//!   That combination also uses `SepCMA`'s recombination weights
//!   `ln(μ + 1) − ln(i)`, rather than the historical `ln((λ + 1)/2) − ln(i)`.
//! - **Margin.** Linear integer axes and stepped float axes with at least two
//!   support points become CMA-ES-driven instead of independently drawn. Log
//!   numeric axes use continuous coordinates and receive no margin. After
//!   every generation the probability of leaving the mean's cell is
//!   lower-bounded by `α = 1/(d·λ)` through a per-axis scaling `A` and a mean
//!   shift (see the `margin` submodule). Categoricals and booleans stay
//!   independent draws, as in Optuna. A space whose only driven axes are
//!   discrete is accepted in this mode.
//! - **Warm start.** At the first sample, completed source trials whose
//!   parameter and recorded-distribution name sets exactly match the live space
//!   and whose values are inside it are mapped into the
//!   unit hypercube and ranked; the best `⌊γN⌋` (`γ =`
//!   [`WARM_START_GAMMA`]) give the initial mean, `σ₀` and `C₀` through
//!   `Σ = α²I + (1/k)Σxᵢxᵢᵀ − μμᵀ`, `σ₀ = det(Σ)^(1/2d)`,
//!   `C₀ = Σ/det(Σ)^(1/d)` (`α =` [`WARM_START_ALPHA`]); the estimate replaces
//!   [`with_initial_sigma`](Cmaes::with_initial_sigma)'s `σ₀`. Too few
//!   compatible sources for `⌊γN⌋ ≥ 1` is an [`Error::Sampler`] from that first
//!   sample, as the reference asserts.
//!
//! Active, separable and margin change the search the state describes, so
//! they are part of the sampler's identity: [`restore_state`](Sampler::restore_state)
//! refuses a blob saved under different settings. Warm start only chooses the
//! starting distribution and is not checked.
//!
//! # State: the acceptance test for the state seam
//!
//! [`state`](Sampler::state) serializes mean, step size, covariance, the cached
//! `B`/`D`, both evolution paths, the generation counter, the current
//! generation's scored offspring and the in-flight offspring map;
//! [`restore_state`](Sampler::restore_state) rebuilds all of it. Two traps that
//! DEHB found the hard way are closed here by construction:
//!
//! 1. **No non-finite float ever enters the blob.** `serde_json` writes a
//!    non-finite `f64` as `null`, which restores as garbage — and the generic
//!    `StateBlob` guard is still open. A non-finite objective is refused before
//!    it can reach the arithmetic, and `CmaesState::sanitize` runs after every
//!    mutation, so the covariance, both paths and `σ` are finite by invariant.
//! 2. **A restore validates its shape.** The blob carries the driven parameter
//!    **names** in schema order, the dimension, `λ` and `μ`;
//!    [`restore_state`](Sampler::restore_state) rejects a structurally
//!    inconsistent blob (wrong matrix lengths, `μ > λ`, a non-finite entry, a
//!    `λ` that contradicts an explicitly configured one) with
//!    [`Error::Sampler`], and the first sample after a restore rejects a blob
//!    whose driven names do not match the live space — the earliest point at
//!    which the live space is known. Every access into a persisted vector is
//!    checked, so no library path can panic on shape drift.
//!
//!    A review found the *one* way that guarantee could still be
//!    escaped: a blob saying `initialised: false` short-circuited the whole
//!    validator, so its dimension went unchecked and then sized an `O(dim²)`
//!    allocation. The dimension is now bounded **before** any branch, and an
//!    uninitialised blob has to be genuinely blank; `tests/cmaes_state_seam.rs`
//!    drives a hostile blob through the real `Study::load` path to pin it.
//!
//! # Determinism
//!
//! Every random draw — the `z_k` normals and the independent draws for the
//! discrete parameters — comes from a [`ChaCha8Rng`] seeded from the study seed
//! through [`seed_for_name`], never from ambient entropy
//! (the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! CMA-ES is **history-dependent**:
//! what it samples depends on which results have arrived, so like
//! [`Tpe`](crate::Tpe), [`Dehb`](crate::Dehb) and every scheduled study it does
//! **not** get trial-number-indexed determinism under parallelism. It gets
//!
//! - **single-worker + fixed seed → fully reproducible** (tested), and
//! - **parallel → replayable, not pre-determined**.
//!
//! Under parallelism there is one further, honest cost: an offspring asked
//! before a generation boundary but told after it is **discarded**, because its
//! `x` was drawn from the previous generation's distribution and admitting it
//! would attribute a fitness to the wrong `N(m, σ²C)`. At most
//! `parallelism − 1` evaluations per generation are lost this way, which is why
//! a parallel CMA-ES study wants `λ ≥ parallelism`.
//!
//! ## Where a resume is exact, and where it is not
//!
//! CMA-ES mutates state at **two** points: at *ask* (the offspring is drawn and
//! recorded as in flight) and at *trial end* (the fitness is admitted and, on a
//! full generation, the distribution advances). The study loop persists seam
//! state after trial end, not after ask — so a resume is exact when the previous
//! handle stopped on a **trial boundary**, which is what a completed `optimize`
//! (or any ask followed by its tell) always does, and is the case the acceptance
//! test pins. A handle torn down *between* an ask and its tell loses that one
//! trial's in-flight record: the resumed sampler simply does not recognise the
//! trial when it finishes, drops its result, and asks one more offspring to fill
//! the generation. Nothing is corrupted — the distribution is untouched and no
//! fitness is misattributed — but the trace is then the replayable, not the
//! pre-determined, one. This is the same boundary [`Dehb`](crate::Dehb)
//! documents, for the same reason.
//!
//! [`Distribution::Float`]: atune_core::space::Distribution::Float
//! [`seed_for_name`]: atune_core::seed::seed_for_name

mod linalg;
mod margin;
mod warm_start;

use atune_core::error::{Error, Result};
use atune_core::sampler::{Random, Sampler, SamplerState};
use atune_core::seed::{rng_from_seed, seed_for_name};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::storage::StateBlob;
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

/// The initial step size `σ₀` without Optuna initialization, in
/// unit-hypercube coordinates ([`Cmaes::new`] defaults to Optuna's `1/6`;
/// this applies with [`Cmaes::with_optuna_init(false)`](Cmaes::with_optuna_init)).
///
/// Hansen's rule of thumb is "about a quarter of the search interval"; the
/// interval here is `[0, 1]` in every driven coordinate by construction, so
/// `0.2` is that rule with a little room to spare. The whole box lies within
/// `±2.5σ₀` of the initial mean, so the first generation covers it without
/// wasting most of its draws on the clamp.
pub const DEFAULT_INITIAL_SIGMA: f64 = 0.2;
/// Optuna's default step size in unit-hypercube coordinates.
const OPTUNA_INITIAL_SIGMA: f64 = 1.0 / 6.0;

/// The largest number of CMA-ES-driven dimensions a space may declare.
///
/// CMA-ES is `O(d²)` in state and `O(d³)` per eigendecomposition, and the study
/// loop rewrites the whole state blob after **every** trial — the exact shape of
/// defect a review caught in DEHB, where a realistic ladder built a
/// 679 KiB blob per trial. At the cap the blob holds `2·d² + d` floats
/// (≈ 8.3 k numbers, well under a megabyte of JSON); above it, full CMA-ES is
/// the wrong algorithm and the answer is a diagonal variant (sep-CMA-ES,
/// VD-CMA), not a bigger blob. A space with more driven dimensions is refused
/// with [`Error::Sampler`] rather than quietly accepted. The opt-in
/// [`Cmaes::with_separable`] keeps the full matrix layout in its state blob, so
/// the cap applies to it as well.
pub const MAX_DIMENSION: usize = 64;

/// The largest population size [`Cmaes::with_population_size`] accepts.
///
/// The current generation's scored offspring live in the state blob, so `λ`
/// bounds `λ·d` persisted floats. `1024` is orders of magnitude above the
/// `4 + ⌊3 ln d⌋` default (17 at `d = 100`) and above any IPOP-style doubling
/// anyone would run by hand.
pub const MAX_POPULATION: usize = 1024;

/// The smallest population size: two offspring, one parent.
pub const MIN_POPULATION: usize = 2;

/// The largest number of still-in-flight offspring the sampler tracks.
///
/// One entry per trial that has been sampled and not yet finished, so the live
/// count is bounded by the study's parallelism. The cap exists only so that a
/// pathological study — thousands of trials paused and never resumed, whose
/// [`after_trial`](Sampler::after_trial) therefore never runs — cannot grow the
/// state blob without bound. Reaching it is
/// [`Error::Backpressure`](atune_core::error::Error::Backpressure) rather than
/// eviction: a forgotten offspring is a trial whose result can never rejoin its
/// generation, and a search that has quietly stopped learning is indistinguishable
/// from one that is working.
const MAX_PENDING: usize = 4096;

/// The clamp applied to the step size after every update.
///
/// `σ` is a length in the unit hypercube: `1e-12` is far below the point where a
/// study has converged for any practical purpose, and `1e3` is a thousand times
/// the box diameter. The clamp is a guard against a runaway
/// `exp((c_σ/d_σ)(‖p_σ‖/χ_d − 1))`, not a tuning knob — inside it, the standard
/// update is untouched.
const SIGMA_MIN: f64 = 1e-12;
/// See [`SIGMA_MIN`].
const SIGMA_MAX: f64 = 1e3;

/// The ceiling on the lazy-eigendecomposition interval, in generations.
///
/// A bound rather than a tuning knob: it keeps
/// [`interval_from_rate`]'s conversion provably in range, and a search that
/// went a million generations without refreshing its basis would be broken for
/// reasons this constant cannot fix.
const MAX_EIGEN_INTERVAL: f64 = 1e6;

/// The fraction `γ` of the best source trials a warm start estimates its
/// distribution from ([`Cmaes::with_warm_start`]): the default of the `cmaes`
/// package's `get_warm_start_mgd`, which Optuna's `source_trials` uses.
pub const WARM_START_GAMMA: f64 = 0.1;

/// The isotropic prior `α` a warm start adds to the estimated covariance as
/// `α²·I` ([`Cmaes::with_warm_start`]): the reference's default.
pub const WARM_START_ALPHA: f64 = 0.1;

/// The guard added to `‖C^(−1/2)yᵢ‖²` before the active update divides by it,
/// as the reference implementation does.
const ACTIVE_EPS: f64 = 1e-8;

/// The state blob producer tag.
const STATE_KIND: &str = "cmaes";
/// The state blob schema version.
const STATE_VERSION: u32 = 1;
/// Optuna initialization changes the update equations. A separate version
/// makes older readers reject the state instead of ignoring its new flag.
const OPTUNA_STATE_VERSION: u32 = 2;

/// The standard CMA-ES population size for `d` dimensions: `4 + ⌊3 ln d⌋`.
///
/// ```
/// use atune::cmaes::default_population_size;
///
/// assert_eq!(default_population_size(1), 4); // ln 1 = 0
/// assert_eq!(default_population_size(2), 6); // 3 ln 2 ≈ 2.08
/// assert_eq!(default_population_size(10), 10); // 3 ln 10 ≈ 6.9
/// ```
#[must_use]
pub fn default_population_size(dim: usize) -> usize {
    let dim_f = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
    let target = 3.0 * dim_f.ln();
    // `⌊3 ln d⌋` by an exhaustive integer scan rather than a lossy `f64 as
    // usize`: `3 ln 65535 < 34`, so 35 comparisons cover every `d` the `u16`
    // bound admits, and `k = 0` always passes (`ln d ≥ 0` for `d ≥ 1`).
    let extra = (0_u32..=34)
        .take_while(|k| f64::from(*k) <= target)
        .count()
        .saturating_sub(1);
    (4 + extra).clamp(MIN_POPULATION, MAX_POPULATION)
}

/// The two standard normal deviates the Box–Muller transform produces from a
/// pair of uniforms.
///
/// `u1` must lie in `(0, 1]` (a zero would make `ln u1` infinite) and `u2` in
/// `[0, 1)`. Both outputs are finite for every admissible input, which is what
/// keeps `NaN` out of the offspring — and therefore out of the covariance and
/// out of the state blob.
///
/// ```
/// use atune::cmaes::box_muller;
///
/// // u1 = 1 gives a zero radius: both deviates are exactly zero.
/// assert_eq!(box_muller(1.0, 0.37), (0.0, 0.0));
/// // r = sqrt(-2 ln u1) = 1 at u1 = e^(-1/2); u2 = 0 puts it on the cosine axis.
/// let (z0, z1) = box_muller((-0.5f64).exp(), 0.0);
/// assert!((z0 - 1.0).abs() < 1e-12 && z1.abs() < 1e-12);
/// ```
#[must_use]
pub fn box_muller(u1: f64, u2: f64) -> (f64, f64) {
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = std::f64::consts::TAU * u2;
    let (sin, cos) = angle.sin_cos();
    (radius * cos, radius * sin)
}

/// Draws `dim` independent standard normal deviates from `rng`.
///
/// Exactly two uniforms are consumed per **pair** of deviates, in
/// `(u1, u2)` order, and an odd `dim` discards the second deviate of the last
/// pair — so the stream a given `(seed, dim)` consumes is fixed and a change to
/// it is a visible change to every CMA-ES trajectory.
fn standard_normals(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(dim.min(MAX_DIMENSION));
    while out.len() < dim {
        // `random::<f64>()` yields `[0, 1)`; `1 − u` moves it to `(0, 1]` so the
        // logarithm is always finite.
        let u1 = 1.0 - rng.random::<f64>();
        let u2 = rng.random::<f64>();
        let (z0, z1) = box_muller(u1, u2);
        out.push(z0);
        if out.len() < dim {
            out.push(z1);
        }
    }
    out
}

/// Maps an objective value to a loss where **smaller is better**, per direction
/// — identical to [`Tpe`](crate::Tpe)'s and [`Dehb`](crate::Dehb)'s.
fn normalize_loss(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Minimize => value,
        Direction::Maximize => -value,
    }
}

/// Whether CMA-ES drives this distribution, i.e. whether its unit coordinate is
/// a genuinely continuous handle on the support.
///
/// See the [module documentation](self) for the reasoning; the short version is
/// that a step function gives the ranking nothing to adapt a covariance from.
///
/// The **span** must be finite too, not merely both bounds. A linear
/// `Float { low: -1e308, high: 1e308 }` validates and has finite bounds, but
/// `high - low` overflows to `+∞`, and
/// [`from_unit`](atune_core::space::Distribution::from_unit) computes
/// `u·(high − low) + low`: every `u > 0` maps to `+∞` (clamped back to `high`)
/// and `u = 0` maps to `0·∞ = NaN`. The map is a constant with one hole in it,
/// not a continuous handle — the same reason a stepped float is excluded, in a
/// harsher form. Driving such an axis also *aborts the study*: `draw_offspring`
/// clamps an out-of-box coordinate to exactly `0.0`, so a `NaN` reaches the
/// assignment and the loop refuses it (`Error::Sampler`, "sampled F64(NaN)"),
/// which would contradict this module's promise that `contains` holds for every
/// kind. Excluded here, the axis is drawn independently like any other
/// non-continuous one, and a space made only of such axes is the same clean
/// "no continuous dimension" refusal an all-discrete space gets. A **log** float
/// can never trip this: both bounds are finite and strictly positive, so
/// `high − low < high` is finite by construction.
fn is_continuous(dist: &Distribution) -> bool {
    match dist {
        Distribution::Float {
            low,
            high,
            step: None,
            ..
        } => low.is_finite() && high.is_finite() && high > low && (high - low).is_finite(),
        // Written out rather than with a wildcard so that a new `Distribution`
        // variant is a compile error here, not a silent "not continuous".
        Distribution::Float { .. }
        | Distribution::Int { .. }
        | Distribution::Cat { .. }
        | Distribution::Bool => false,
    }
}

/// The Covariance Matrix Adaptation Evolution Strategy.
///
/// A stateful [`Sampler`]: it carries a mean, a step size, a covariance matrix
/// and two evolution paths across trials, and persists them through the
/// sampler state seam. See the [module documentation](self) for the algorithm, the
/// constants, the mixed-space rule and the determinism statement.
///
/// ```
/// use atune::cmaes::Cmaes;
///
/// let cmaes = Cmaes::new().with_initial_sigma(0.3);
/// assert_eq!(cmaes.initial_sigma(), 0.3);
/// // Nothing is known about the search distribution until the first sample:
/// // CMA-ES learns its dimension from the study's declared space.
/// assert_eq!(cmaes.generation(), 0);
/// assert!(cmaes.driven().is_empty());
/// ```
#[derive(Debug)]
pub struct Cmaes {
    /// The immutable configuration.
    config: Config,
    /// The evolving state, behind interior mutability so `&self` suffices
    /// (the [`Sampler`] seam is shared across worker threads).
    state: Mutex<CmaesState>,
}

/// The knobs a caller may set before the search starts.
#[derive(Debug, Clone, PartialEq)]
struct Config {
    /// The initial step size `σ₀`.
    sigma0: f64,
    /// An explicit value from [`Cmaes::with_initial_sigma`], which takes
    /// precedence over the Optuna-compatible default.
    sigma0_override: bool,
    /// An explicit population size, or `None` for
    /// [`default_population_size`].
    lambda: Option<usize>,
    /// The algorithm variants that change the search (all off here;
    /// [`Cmaes::new`] turns on Optuna initialization).
    settings: Settings,
    /// The usable source trials of [`Cmaes::with_warm_start`], or `None`.
    warm_start: Option<Vec<warm_start::Source>>,
}

impl Default for Config {
    /// The standard step size and population with every setting off — the
    /// earlier default; [`Cmaes::new`] adds Optuna initialization.
    fn default() -> Self {
        Self {
            sigma0: DEFAULT_INITIAL_SIGMA,
            sigma0_override: false,
            lambda: None,
            settings: Settings::default(),
            warm_start: None,
        }
    }
}

/// The opt-in variants that change what the search *is*, persisted in the
/// state blob so a restore under different settings is refused.
///
/// Every field defaults to `false` and the whole struct is omitted from the
/// blob when it is the default, so a default sampler's blob is byte-for-byte
/// the one it wrote before these settings existed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "these persisted opt-in flags are independent compatibility settings"
)]
struct Settings {
    /// Active covariance update with negative weights.
    #[serde(default)]
    active: bool,
    /// sep-CMA-ES: a diagonal covariance.
    #[serde(default)]
    separable: bool,
    /// CMA-ES with margin on integer and stepped axes.
    #[serde(default)]
    margin: bool,
    /// Optuna-compatible initialization and bounded offspring resampling.
    #[serde(default, skip_serializing_if = "is_false")]
    optuna_init: bool,
}

/// Keeps the pre-Optuna default state representation byte-identical.
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if passes the field by reference"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

impl Settings {
    /// Whether every setting is off.
    #[allow(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde's skip_serializing_if passes the field by reference"
    )]
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

impl Default for Cmaes {
    /// [`Cmaes::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Cmaes {
    /// A CMA-ES sampler with the standard defaults: Optuna initialization
    /// ([`with_optuna_init`](Cmaes::with_optuna_init)) **on**, so
    /// `σ₀ = 1/6` and one independent startup trial, the other settings off,
    /// `λ = `[`default_population_size`]`(d)`, the mean at the centre of the
    /// unit hypercube and `C = I`.
    ///
    /// Optuna initialization became the default after the other settings.
    /// `Cmaes::new().with_optuna_init(false)` is the earlier default
    /// (`σ₀ = `[`DEFAULT_INITIAL_SIGMA`]), bit for bit, and the only
    /// configuration that restores its version-1 state blobs.
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// assert!(Cmaes::new().optuna_init());
    /// assert!(!Cmaes::new().with_optuna_init(false).optuna_init());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: Config {
                settings: Settings {
                    optuna_init: true,
                    ..Settings::default()
                },
                ..Config::default()
            },
            state: Mutex::new(CmaesState::default()),
        }
    }

    /// Sets the initial step size `σ₀`, in unit-hypercube coordinates.
    ///
    /// A non-finite or non-positive value is refused (the default is kept)
    /// rather than becoming a `NaN` in the first generation; the value is
    /// clamped into the same `[1e-12, 1e3]` guard band every later `σ` is.
    #[must_use]
    pub fn with_initial_sigma(mut self, sigma: f64) -> Self {
        if sigma.is_finite() && sigma > 0.0 {
            self.config.sigma0 = sigma.clamp(SIGMA_MIN, SIGMA_MAX);
            self.config.sigma0_override = true;
        }
        self
    }

    /// Turns Optuna-compatible initialization on or off (on by default).
    ///
    /// On, the first trial is drawn independently while the study has no completed
    /// trial. CMA-ES then uses `σ₀ = 1/6` in unit-hypercube coordinates. With
    /// separable mode, out-of-bounds offspring are resampled up to `10·d` times
    /// before clipping the final candidate. An explicit
    /// [`with_initial_sigma`](Cmaes::with_initial_sigma) still takes precedence.
    /// The setting changes the sampler
    /// identity and cannot be changed when restoring its state. Its snapshots
    /// use version 2 so older readers reject them; with it off every other
    /// setting keeps the existing version-1 format. Off is the earlier
    /// default (`σ₀ = `[`DEFAULT_INITIAL_SIGMA`], no independent startup
    /// trial), which a version-1 blob needs:
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// let legacy = Cmaes::new().with_optuna_init(false);
    /// assert!(!legacy.optuna_init());
    /// assert_eq!(legacy.initial_sigma(), atune::cmaes::DEFAULT_INITIAL_SIGMA);
    /// assert!((Cmaes::new().initial_sigma() - 1.0 / 6.0).abs() < 1e-15);
    /// ```
    #[must_use]
    pub const fn with_optuna_init(mut self, on: bool) -> Self {
        self.config.settings.optuna_init = on;
        self
    }

    /// Overrides the population size `λ`.
    ///
    /// Clamped into `[`[`MIN_POPULATION`]`, `[`MAX_POPULATION`]`]`. A larger `λ`
    /// buys global search power at the cost of a slower convergence rate — the
    /// IPOP/BIPOP restart strategies exist to schedule that trade-off and are
    /// deliberately **not** implemented here.
    ///
    /// Setting this also makes the population size part of the sampler's
    /// identity: [`restore_state`](Sampler::restore_state) refuses a blob saved
    /// under a different `λ`, because the weights, `μ_eff` and every learning
    /// rate derived from it describe a different search.
    #[must_use]
    pub fn with_population_size(mut self, lambda: usize) -> Self {
        self.config.lambda = Some(lambda.clamp(MIN_POPULATION, MAX_POPULATION));
        self
    }

    /// Turns the **active** covariance update on or off (off by default).
    ///
    /// Active CMA-ES (Jastrebski & Arnold, *Improving Evolution Strategies
    /// through Active Covariance Matrix Adaptation*, CEC 2006) also learns from
    /// the *worst* offspring: the weight vector extends to all `λ` ranks with
    /// negative weights for the bottom half, and the covariance update
    /// actively shrinks variance along directions that produced bad steps. The
    /// weights and the positive-definiteness rescaling are Hansen's tutorial
    /// (2016), eqs. 46–53, the default weights of the `cmaes` package Optuna's
    /// `CmaEsSampler` builds. The mean, both evolution paths and `σ` use only
    /// the positive weights and are unchanged. See the [module
    /// documentation](self#opt-in-settings).
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// let cmaes = Cmaes::new().with_active(true);
    /// assert!(cmaes.active());
    /// assert!(!Cmaes::new().active());
    /// ```
    #[must_use]
    pub const fn with_active(mut self, on: bool) -> Self {
        self.config.settings.active = on;
        self
    }

    /// Turns **separable** mode (sep-CMA-ES) on or off (off by default).
    ///
    /// Ros & Hansen, *A Simple Modification in CMA-ES Achieving Linear Time and
    /// Space Complexity*, PPSN 2008: the covariance is constrained to be
    /// diagonal and its learning rates `c₁`, `c_μ` are multiplied by
    /// `(d + 2)/3`, so it adapts faster on separable problems and never needs an
    /// eigendecomposition. Optuna's `use_separable_cma=True`. See the [module
    /// documentation](self#opt-in-settings).
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when `on` and [`with_margin`](Cmaes::with_margin) or
    /// [`with_warm_start`](Cmaes::with_warm_start) is already set: Optuna does
    /// not support either combination, and neither does this sampler.
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// let cmaes = Cmaes::new().with_separable(true)?;
    /// assert!(cmaes.separable());
    /// // Margin cannot be added to separable mode (nor the other way round).
    /// assert!(cmaes.with_margin(true).is_err());
    /// # Ok::<(), atune::Error>(())
    /// ```
    pub fn with_separable(mut self, on: bool) -> Result<Self> {
        if on && self.config.settings.margin {
            return Err(incompatible("with_margin", "with_separable"));
        }
        if on && self.config.warm_start.is_some() {
            return Err(incompatible("with_warm_start", "with_separable"));
        }
        self.config.settings.separable = on;
        Ok(self)
    }

    /// Turns **CMA-ES with margin** on or off (off by default).
    ///
    /// Hamano, Saito, Nomura & Shirakawa, *CMA-ES with Margin:
    /// Lower-Bounding Marginal Probability for Mixed-Integer Black-Box
    /// Optimization*, GECCO 2022; Optuna's `with_margin=True`. Integer axes
    /// and stepped float axes join the CMA-ES-driven dimensions, and after
    /// every generation the probability of sampling outside the mean's cell on
    /// each of them is kept at or above `α = 1/(d·λ)`, so a discrete parameter
    /// cannot freeze while the continuous ones converge. Categoricals and
    /// booleans stay independent draws. See the [module
    /// documentation](self#opt-in-settings).
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when `on` and
    /// [`with_separable`](Cmaes::with_separable) is already set (Optuna's
    /// restriction).
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    ///
    /// let cmaes = Cmaes::new().with_margin(true)?.with_active(true);
    /// assert!(cmaes.margin() && cmaes.active());
    /// # Ok::<(), atune::Error>(())
    /// ```
    pub fn with_margin(mut self, on: bool) -> Result<Self> {
        if on && self.config.settings.separable {
            return Err(incompatible("with_separable", "with_margin"));
        }
        self.config.settings.margin = on;
        Ok(self)
    }

    /// **Warm starts** the search from a related study's trials (WS-CMA-ES).
    ///
    /// Nomura, Watanabe, Akimoto, Ozaki & Onishi, *Warm Starting CMA-ES for
    /// Hyperparameter Optimization*, AAAI 2021; Optuna's `source_trials`. The
    /// completed single-objective trials with a finite value are kept; at the
    /// first sample, those whose parameter and recorded-distribution name sets
    /// exactly match the live search space and whose values fit its support are
    /// ranked under the live study's direction, and
    /// the best [`WARM_START_GAMMA`] of them give the initial mean, step size
    /// and covariance (see the [module documentation](self#opt-in-settings)),
    /// replacing the box centre, [`with_initial_sigma`](Cmaes::with_initial_sigma)
    /// and `C = I`.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when [`with_separable`](Cmaes::with_separable) is
    /// already set (Optuna's restriction), or when no trial is completed with
    /// one finite objective value. Too few *matching* sources is only known
    /// once the space is, and is an [`Error::Sampler`] from the first sample.
    ///
    /// ```
    /// use atune::cmaes::Cmaes;
    /// use atune::id::{StudyId, TrialId, TrialNumber};
    /// use atune::{FrozenTrial, ParamValue, TrialState};
    ///
    /// // Twenty finished trials of an earlier study over `x`.
    /// let sources = (0..20_u32).map(|n| {
    ///     let (id, number) = (TrialId::new(n.into()), TrialNumber::new(n.into()));
    ///     let mut trial = FrozenTrial::new(id, number, StudyId::new(1), 0);
    ///     let x = f64::from(n) / 20.0;
    ///     trial.state = TrialState::Complete;
    ///     trial.params.insert("x", ParamValue::F64(x));
    ///     trial.distributions.insert(
    ///         "x".into(),
    ///         atune::space::Distribution::float(0.0, 1.0).unwrap(),
    ///     );
    ///     trial.values = Some(vec![x * x]);
    ///     trial
    /// });
    /// let cmaes = Cmaes::new().with_warm_start(sources)?;
    /// assert!(cmaes.warm_started());
    /// # Ok::<(), atune::Error>(())
    /// ```
    pub fn with_warm_start<I>(mut self, trials: I) -> Result<Self>
    where
        I: IntoIterator<Item = FrozenTrial>,
    {
        if self.config.settings.separable {
            return Err(incompatible("with_separable", "with_warm_start"));
        }
        let sources = warm_start::sources(trials);
        if sources.is_empty() {
            return Err(Error::Sampler(
                "cma-es warm start needs at least one completed source trial with a single \
                 finite objective value"
                    .into(),
            ));
        }
        self.config.warm_start = Some(sources);
        Ok(self)
    }

    /// The configured initial step size `σ₀`.
    #[must_use]
    pub const fn initial_sigma(&self) -> f64 {
        if self.config.settings.optuna_init && !self.config.sigma0_override {
            OPTUNA_INITIAL_SIGMA
        } else {
            self.config.sigma0
        }
    }

    /// Whether the active covariance update is on ([`Cmaes::with_active`]).
    #[must_use]
    pub const fn active(&self) -> bool {
        self.config.settings.active
    }

    /// Whether separable mode is on ([`Cmaes::with_separable`]).
    #[must_use]
    pub const fn separable(&self) -> bool {
        self.config.settings.separable
    }

    /// Whether Optuna-compatible initialization is on.
    #[must_use]
    pub const fn optuna_init(&self) -> bool {
        self.config.settings.optuna_init
    }

    /// Whether CMA-ES with margin is on ([`Cmaes::with_margin`]).
    #[must_use]
    pub const fn margin(&self) -> bool {
        self.config.settings.margin
    }

    /// Whether the search warm starts from source trials
    /// ([`Cmaes::with_warm_start`]).
    #[must_use]
    pub const fn warm_started(&self) -> bool {
        self.config.warm_start.is_some()
    }

    /// The number of completed generations.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.state.lock().map_or(0, |state| state.generation)
    }

    /// The current step size `σ`, or `None` before the first sample.
    #[must_use]
    pub fn sigma(&self) -> Option<f64> {
        let state = self.state.lock().ok()?;
        state.initialised.then_some(state.sigma)
    }

    /// The distribution mean in **unit-hypercube** coordinates, in the order of
    /// [`driven`](Cmaes::driven); `None` before the first sample.
    #[must_use]
    pub fn mean(&self) -> Option<Vec<f64>> {
        let state = self.state.lock().ok()?;
        state.initialised.then(|| state.mean.clone())
    }

    /// The covariance matrix `C` as `dim` rows of `dim` entries, in the order of
    /// [`driven`](Cmaes::driven); `None` before the first sample.
    #[must_use]
    pub fn covariance(&self) -> Option<Vec<Vec<f64>>> {
        let state = self.state.lock().ok()?;
        if !state.initialised {
            return None;
        }
        let dim = state.dim;
        Some(
            (0..dim)
                .map(|i| {
                    (0..dim)
                        .map(|j| linalg::at(&state.cov, dim, i, j))
                        .collect()
                })
                .collect(),
        )
    }

    /// The population size `λ`, or `None` before the first sample fixes the
    /// dimension.
    #[must_use]
    pub fn population_size(&self) -> Option<usize> {
        let state = self.state.lock().ok()?;
        state.initialised.then_some(state.lambda)
    }

    /// The names of the parameters CMA-ES drives, in schema order.
    ///
    /// Empty before the first sample. Everything in the study's space that is
    /// *not* here is drawn independently — see the [module
    /// documentation](self)'s mixed-space rule.
    #[must_use]
    pub fn driven(&self) -> Vec<String> {
        self.state
            .lock()
            .map(|state| state.driven.clone())
            .unwrap_or_default()
    }

    /// How many times a degenerate covariance has been reset to the identity.
    ///
    /// Zero on any healthy search. A non-zero count means the eigendecomposition
    /// could not be trusted (non-convergence, or a spectrum that collapsed) and
    /// the recovery documented in the [module documentation](self) fired — the
    /// alternative would have been a `NaN` in the persisted state or a panic on
    /// a library path, and both are forbidden.
    #[must_use]
    pub fn covariance_resets(&self) -> u64 {
        self.state.lock().map_or(0, |state| state.resets)
    }

    /// Locks the interior state, mapping a poisoned lock to a sampler error
    /// rather than panicking.
    fn lock_state(&self) -> Result<MutexGuard<'_, CmaesState>> {
        self.state
            .lock()
            .map_err(|_| Error::Sampler("cma-es state lock was poisoned".into()))
    }

    /// Whether this sampler drives `dist` with the search distribution:
    /// every continuous axis, plus — under [`Cmaes::with_margin`] — every
    /// integer or stepped axis with at least two support points.
    fn drives(&self, dist: &Distribution) -> bool {
        is_continuous(dist)
            || (self.config.settings.margin
                && (margin::is_discrete_axis(dist) || margin::is_log_axis(dist)))
    }

    /// The driven parameter names of `space`, in schema order, validated
    /// against the dimension cap.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the space has no driven dimension at all, or
    /// more than [`MAX_DIMENSION`] of them.
    fn driven_names(&self, space: &SpaceSchema) -> Result<Vec<String>> {
        let names: Vec<String> = space
            .iter()
            .filter(|spec| self.drives(spec.distribution()))
            .map(|spec| spec.name().to_owned())
            .collect();
        if names.is_empty() && self.config.settings.margin {
            return Err(Error::Sampler(format!(
                "cma-es with margin has no dimension to adapt: none of the {} declared \
                 parameter(s) is a float range with high > low or an integer or stepped range \
                 with two or more values. Categoricals and booleans are drawn independently; use \
                 Tpe (which models every kind) or Random for this space",
                space.len()
            )));
        }
        if names.is_empty() {
            return Err(Error::Sampler(format!(
                "cma-es has no continuous dimension to adapt: none of the {} declared \
                 parameter(s) is an unstepped float range with high > low. CMA-ES adapts the \
                 covariance of a continuous Gaussian; on a categorical, boolean, integer or \
                 stepped axis the objective is piecewise constant and there is nothing to \
                 learn. Use Tpe (which models every kind) or Random for this space",
                space.len()
            )));
        }
        if names.len() > MAX_DIMENSION {
            return Err(Error::Sampler(format!(
                "cma-es refuses {} continuous dimensions (the cap is {MAX_DIMENSION}): the \
                 covariance is O(d^2) state that the study loop rewrites after every trial, \
                 and its eigendecomposition is O(d^3). Above the cap a diagonal variant \
                 (sep-CMA-ES, VD-CMA) is the right algorithm, not a larger state blob",
                names.len()
            )));
        }
        Ok(names)
    }
}

impl Sampler for Cmaes {
    /// The study's declared space, verbatim.
    ///
    /// CMA-ES evolves a fixed-dimension distribution, so it wants a declared
    /// [`SpaceSchema`]. A define-by-run study (no declared space) yields an
    /// empty relative space, which routes every parameter through
    /// [`sample_independent`](Sampler::sample_independent)'s uniform fallback —
    /// the same stance [`Dehb`](crate::Dehb) takes, for the same reason.
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::empty))
    }

    /// Draws one offspring `x = m + σ·B·D·z` and turns it into an assignment.
    ///
    /// The driven coordinates come from the offspring; every other parameter is
    /// drawn independently (see the [module documentation](self)). Every
    /// returned value lies in its declared support: it is produced through
    /// [`Distribution::from_unit`](atune_core::space::Distribution::from_unit)
    /// of a coordinate clamped into `[0, 1]`, so
    /// [`contains`](atune_core::space::Distribution::contains) holds for every
    /// kind — log, stepped, integral, categorical, boolean.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the space has no continuous dimension, has more
    /// than [`MAX_DIMENSION`] of them, when the live space's driven parameters
    /// disagree with the restored state's (the shape check the DEHB review asked
    /// for, made at the first moment the live space is known), or when the state
    /// lock is poisoned; under [`Cmaes::with_warm_start`], also when the
    /// first sample finds too few compatible source trials or the study is
    /// multi-objective. [`Error::InvalidSpace`] if a declared distribution is
    /// malformed.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut assignment = Assignment::new();
        if space.is_empty() {
            return Ok(assignment);
        }
        let driven = self.driven_names(space)?;

        // Optuna's startup threshold counts successfully completed trials.
        // Keep this before CMA-ES initialization so the startup sample does
        // not enter its first population.
        if self.config.settings.optuna_init
            && study.completed().next().is_none()
            && !self.lock_state()?.initialised
        {
            for spec in space {
                assignment.insert(
                    spec.name(),
                    Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?,
                );
            }
            return Ok(assignment);
        }

        let offspring = {
            let mut state = self.lock_state()?;
            if !state.initialised {
                let warm = match &self.config.warm_start {
                    Some(sources) => {
                        let [direction] = study.directions() else {
                            return Err(Error::Sampler(
                                "cma-es warm start needs a single-objective study".into(),
                            ));
                        };
                        Some(warm_start::estimate(
                            sources,
                            space,
                            &driven,
                            *direction,
                            WARM_START_GAMMA,
                            WARM_START_ALPHA,
                        )?)
                    }
                    None => None,
                };
                state.initialise(&self.config, &driven, warm);
            }
            state.check_shape(&driven)?;
            state.refresh_axes(space);
            let mut rng = rng_from_seed(seed_for_name(trial.sampler_seed, STATE_KIND));
            let offspring = state.draw_offspring(&mut rng);
            state.record_pending(trial.number.get(), offspring.clone())?;
            offspring
        };

        let mut next = 0usize;
        for spec in space {
            let value = if self.drives(spec.distribution()) {
                let coord = offspring.x.get(next).copied().unwrap_or(0.5);
                next += 1;
                spec.distribution().from_unit(coord)?
            } else {
                Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?
            };
            assignment.insert(spec.name(), value);
        }
        Ok(assignment)
    }

    /// The uniform draw for a parameter the relative space did not cover, and
    /// the draw every non-continuous parameter uses — keyed on
    /// `(sampler seed, name)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `dist` is malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    /// Admits the finished trial's offspring to the current generation and, when
    /// the generation is full, runs the update.
    ///
    /// The trial's in-flight offspring is taken **unconditionally and first**, so
    /// every path out of this method releases it and the pending map cannot grow
    /// with trials that ended without contributing (the leak a review
    /// found in DEHB). The offspring then joins the generation only if all of
    /// the following hold; otherwise it is dropped, which is never an error:
    ///
    /// - it belongs to the **current** generation. An offspring drawn before a
    ///   generation boundary and told after it was sampled from a distribution
    ///   that no longer exists; scoring it against the new one would attribute a
    ///   fitness to the wrong `N(m, σ²C)`. Unreachable under a single worker.
    /// - the study is single-objective and the trial carries a value;
    /// - the loss is **finite**. `NaN` is the diverged run and `±∞` the standard
    ///   report of a blown-up configuration; either would propagate through the
    ///   weighted recombination into the mean, the paths and the covariance, and
    ///   from there into a JSON state blob that writes it as `null`. Refusing it
    ///   here is what makes the module's "nothing non-finite reaches the blob"
    ///   true at the source rather than only at the sanitizer.
    /// - the trial **evaluated the driven coordinates that were bred**. The study
    ///   loop samples every trial, including one created from a
    ///   [`TrialTemplate`](atune_core::trial::TrialTemplate) (enqueued, retried
    ///   or forked by PBT) whose fixed values then override the drawn ones —
    ///   DEHB's poisoned-population bug. The check re-derives each driven value
    ///   forward through `from_unit` (exact: the same pure function on the same
    ///   input, where `to_unit` would need a tolerance) and compares it to the
    ///   record. Non-driven parameters are deliberately **not** compared: they
    ///   are not part of the distribution CMA-ES adapts, so an override there
    ///   leaves the fitness a perfectly valid sample of the driven coordinates.
    ///
    /// # Errors
    ///
    /// Never — a failure here must not fail the trial, so a poisoned lock is
    /// swallowed and the update simply skipped.
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        let Ok(mut state) = self.lock_state() else {
            return Ok(());
        };
        let Some(offspring) = state.pending.remove(&trial.number.get()) else {
            return Ok(());
        };
        if offspring.generation != state.generation {
            return Ok(());
        }
        let Some(value) = trial.single_objective_value() else {
            return Ok(());
        };
        let [direction] = study.directions() else {
            return Ok(());
        };
        let loss = normalize_loss(value, *direction);
        if !loss.is_finite() {
            return Ok(());
        }
        let Some(space) = study.space() else {
            return Ok(());
        };
        if !evaluated_the_bred_coordinates(space, &trial.params, &state.driven, &offspring.x) {
            return Ok(());
        }
        state.refresh_axes(space);
        state.admit(loss, offspring.x);
        Ok(())
    }

    /// The whole CMA-ES machine as a versioned blob — mean, `σ`, `C`, the cached
    /// `B`/`D`, both evolution paths, the generation counter, the current
    /// generation's scored offspring and the in-flight offspring map.
    ///
    /// `C^(−1/2)` is deliberately **not** persisted: it is an exact function of
    /// `B` and `D` through this crate's own loops, so recomputing it on restore
    /// is bit-identical and saves a `dim²` block in a blob the loop rewrites
    /// after every trial.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned;
    /// [`Error::Storage`] if the state cannot be
    /// serialized.
    fn state(&self) -> Result<Option<SamplerState>> {
        let state = self.lock_state()?;
        // An initialized machine owns its equations even if a builder is
        // later applied to the live sampler's configuration, so its own
        // setting picks the version and the configuration it ran under can
        // restore it; a blank machine follows the configuration.
        let optuna_init = if state.initialised {
            state.settings.optuna_init
        } else {
            self.optuna_init()
        };
        let version = if optuna_init {
            OPTUNA_STATE_VERSION
        } else {
            STATE_VERSION
        };
        Ok(Some(StateBlob::encode(STATE_KIND, version, &*state)?))
    }

    /// Rebuilds the CMA-ES machine from a persisted blob so a reopened study
    /// continues identically.
    ///
    /// This is the seam CMA-ES exists to test: the covariance and the evolution
    /// paths are accumulated history that **cannot** be recomputed from the trial
    /// record, so a resume that lost them would keep running and silently search
    /// a different landscape.
    ///
    /// The blob is validated before it is adopted — never trusted (the second
    /// trap the DEHB review left behind). Everything checkable without the
    /// live space is checked here: the producer and version, the **dimension**
    /// (bounded by [`MAX_DIMENSION`] *before* any other branch, because it is
    /// what every allocation below is sized from), the structural consistency of
    /// every persisted vector against that dimension,
    /// `2 ≤ μ·2 ≤ λ ≤ `[`MAX_POPULATION`], a strictly positive finite `σ`,
    /// strictly positive axis scales, that every float is finite, that the
    /// cached eigendecomposition is not stamped in the *future* of the
    /// generation counter (which would freeze the lazy update and leave `B`,
    /// `D` and `C^(−1/2)` describing a covariance that kept moving), that a blob
    /// claiming to be **uninitialised** really is blank rather than carrying a
    /// distribution the flag would have exempted from every check, and that the
    /// recorded `λ` matches an explicitly configured one, and that the opt-in
    /// settings (active, separable, margin, Optuna initialization) match the configured ones, with
    /// margin's axis scaling and separable mode's diagonal covariance shaped
    /// accordingly. The one thing that
    /// cannot be checked here is the identity of the **driven parameters**,
    /// because the framework restores state before any space is known; that
    /// check runs at the first
    /// [`sample_relative`](Sampler::sample_relative) instead, and is equally a
    /// typed [`Error::Sampler`].
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the blob is not a CMA-ES blob of the expected
    /// version (a version-1 blob, the legacy initialization, restores only
    /// into [`with_optuna_init(false)`](Cmaes::with_optuna_init), and the
    /// error says so), fails any structural check, contradicts an explicitly configured
    /// population size, or the lock is poisoned.
    /// [`Error::Storage`] if the payload cannot be
    /// decoded at all.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        let version = if self.optuna_init() {
            OPTUNA_STATE_VERSION
        } else {
            STATE_VERSION
        };
        // The two known versions are the two initializations, whose update
        // equations differ: adopting one under the other would silently
        // continue a different search, so the refusal names the builder that
        // restores it.
        if blob.kind == STATE_KIND && blob.version != version {
            let builder = match blob.version {
                STATE_VERSION => Some("Cmaes::new().with_optuna_init(false)"),
                OPTUNA_STATE_VERSION => Some("Cmaes::new().with_optuna_init(true)"),
                _ => None,
            };
            if let Some(builder) = builder {
                return Err(Error::Sampler(format!(
                    "cma-es cannot restore a {STATE_KIND}/v{} state blob into a sampler expecting \
                     {STATE_KIND}/v{version}: v{STATE_VERSION} is the legacy initialization and \
                     v{OPTUNA_STATE_VERSION} Optuna initialization (the default); restore it with \
                     {builder}",
                    blob.version
                )));
            }
        }
        if !blob.is(STATE_KIND, version) {
            return Err(Error::Sampler(format!(
                "cma-es cannot restore a {}/v{} state blob (expected \
                 {STATE_KIND}/v{version})",
                blob.kind, blob.version
            )));
        }
        let mut restored: CmaesState = blob.decode()?;
        restored.validate(&self.config)?;
        // `C^(-1/2)` is derived, not persisted; rebuild it before the state goes
        // live so no sampling path can meet an empty one.
        restored.inv_sqrt = linalg::inv_sqrt(&restored.basis, &restored.scales, restored.dim);
        let mut state = self.lock_state()?;
        *state = restored;
        Ok(())
    }

    /// A no-op: CMA-ES's randomness is keyed on
    /// [`TrialMeta::sampler_seed`](atune_core::trial::TrialMeta::sampler_seed)
    /// and the study seed, so there is no auxiliary stream for a reseed to move —
    /// the same argument [`Tpe`](crate::Tpe) and [`Dehb`](crate::Dehb) document.
    fn reseed(&self, _seed: u64) {}
}

/// The typed refusal of a setting combination Optuna does not support either.
fn incompatible(set: &str, requested: &str) -> Error {
    Error::Sampler(format!(
        "cma-es cannot combine `{set}` with `{requested}`: margin and warm start are defined \
         for the full covariance, and separable mode keeps only its diagonal (Optuna's \
         CmaEsSampler refuses the same combinations)"
    ))
}

/// Whether the driven coordinates a finished trial actually evaluated are the
/// ones its offspring carried.
///
/// The offspring's `x` is one unit coordinate per driven parameter, in the order
/// of [`CmaesState::driven`], and
/// [`sample_relative`](Sampler::sample_relative) turned each into the value the
/// study loop wrote to storage. Mapping the coordinate *forward* again and
/// comparing the resulting [`ParamValue`]s is an **exact** equality test — it
/// re-runs the same pure function on the same input — where comparing unit
/// coordinates would need a tolerance, because `to_unit ∘ from_unit` is not the
/// identity for every support.
///
/// `false` — drop the offspring, score nothing — when the shape disagrees, a
/// driven parameter is missing from the record or from the space, its
/// distribution can no longer map the coordinate, or any value differs.
fn evaluated_the_bred_coordinates(
    space: &SpaceSchema,
    params: &Assignment,
    driven: &[String],
    x: &[f64],
) -> bool {
    if driven.len() != x.len() {
        return false;
    }
    driven.iter().enumerate().all(|(k, name)| {
        let (Some(dist), Some(recorded), Some(coord)) =
            (space.distribution(name), params.get(name), x.get(k))
        else {
            return false;
        };
        dist.from_unit(*coord).is_ok_and(|bred| bred == *recorded)
    })
}

// =========================================================================
// The evolving state (serialized through the sampler state seam)
// =========================================================================

/// One in-flight offspring: the point a trial was asked to evaluate, and the
/// generation whose distribution produced it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Offspring {
    /// The generation the point was drawn in.
    generation: u64,
    /// The unit-space coordinates, one per driven parameter.
    x: Vec<f64>,
}

/// One scored member of the current generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Scored {
    /// The direction-normalized loss (smaller is better). Always finite.
    loss: f64,
    /// The unit-space coordinates that earned it.
    x: Vec<f64>,
}

/// The learning rates and weights, all derived from `(dim, lambda)`.
///
/// Recomputed on construction and on restore rather than persisted: they are a
/// pure function of two integers that the blob already carries, so persisting
/// them would be a second source of truth that could disagree with the first.
#[derive(Debug, Clone, PartialEq)]
struct Constants {
    /// The recombination weights, `mu` of them, summing to 1.
    weights: Vec<f64>,
    /// The variance-effective selection mass `μ_eff`.
    mu_eff: f64,
    /// Step-size path cumulation `c_σ`.
    c_sigma: f64,
    /// Step-size damping `d_σ`.
    d_sigma: f64,
    /// Covariance path cumulation `c_c`.
    c_c: f64,
    /// Rank-one learning rate `c₁`.
    c_1: f64,
    /// Rank-μ learning rate `c_μ`.
    c_mu: f64,
    /// `E‖N(0, I)‖`, the expected length of a standard normal vector.
    chi_n: f64,
    /// Generations between eigendecompositions (the lazy-update interval).
    eigen_interval: u64,
    /// The active update's negative weights for ranks `μ…λ−1` (best first),
    /// empty unless [`Cmaes::with_active`] is on.
    negative_weights: Vec<f64>,
    /// `Σⱼ wⱼ` over every weight the covariance update uses: exactly `1` by
    /// default, `1 − α⁻` under the active update.
    weight_sum: f64,
}

impl Constants {
    /// Derives every constant from the dimension and population size, exactly as
    /// tabulated in the [module documentation](self), with every opt-in setting
    /// off. The library builds through [`Constants::with_settings`]; the
    /// default-settings shorthand is what the unit tests read.
    #[cfg(test)]
    fn new(dim: usize, lambda: usize) -> Self {
        Self::with_settings(dim, lambda, Settings::default())
    }

    /// The constants under the given opt-in settings (see the [module
    /// documentation](self#opt-in-settings)): separable mode scales `c₁` and
    /// `c_μ` by `(d + 2)/3` and decomposes every generation; active mode adds
    /// the negative weights. Margin changes no constant.
    fn with_settings(dim: usize, lambda: usize, settings: Settings) -> Self {
        // Both are capped (`MAX_DIMENSION`, `MAX_POPULATION`), so `u16` holds
        // them and the conversion to `f64` is exact and lossless.
        let n = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
        let lambda = lambda.clamp(MIN_POPULATION, MAX_POPULATION);
        let lambda_f = f64::from(u16::try_from(lambda).unwrap_or(u16::MAX));
        let mu = (lambda / 2).max(1);
        // Optuna warns and ignores sep-CMA-ES in a one-dimensional space.
        let separable = settings.separable && dim > 1;

        // SepCMA uses ln(μ+1); preserve the historical full-CMA weights on
        // every path except the explicit Optuna-compatible separable mode.
        let weight_base = if separable && settings.optuna_init {
            f64::from(u16::try_from(mu + 1).unwrap_or(u16::MAX))
        } else {
            f64::midpoint(lambda_f, 1.0)
        };
        let raw: Vec<f64> = (1..=mu)
            .map(|i| {
                let i_f = f64::from(u16::try_from(i).unwrap_or(u16::MAX));
                weight_base.ln() - i_f.ln()
            })
            .collect();
        let sum: f64 = raw.iter().sum();
        let weights: Vec<f64> = if sum > 0.0 && sum.is_finite() {
            raw.iter().map(|w| w / sum).collect()
        } else {
            // Reachable only at λ = 2, where the single raw weight is
            // ln(1.5) − ln(1) > 0, so this is the belt for a future λ = 1.
            let uniform = 1.0 / f64::from(u16::try_from(mu).unwrap_or(1));
            vec![uniform; mu]
        };
        let sum_squares: f64 = weights.iter().map(|w| w * w).sum();
        let mu_eff = if sum_squares > 0.0 {
            1.0 / sum_squares
        } else {
            1.0
        };

        let c_sigma = (mu_eff + 2.0) / (n + mu_eff + if separable { 3.0 } else { 5.0 });
        let d_sigma = 1.0 + c_sigma + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0);
        let c_c = if separable {
            4.0 / (n + 4.0)
        } else {
            (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
        };
        // α_cov = 2 throughout, as in the tutorial and the reference.
        let c_1 = 2.0 / ((n + 1.3).powi(2) + mu_eff);
        let c_mu =
            (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0).powi(2) + mu_eff));
        let c_mu = c_mu.max(0.0);
        let (c_1, c_mu) = if separable {
            // Ros & Hansen (2008): a diagonal model has d, not d(d+1)/2, free
            // parameters, so it can learn (d + 2)/3 times faster. Exactly 1 at
            // d = 1, where the two models coincide.
            let factor = (n + 2.0) / 3.0;
            let cmu_full = 2.0 / mu_eff / ((n + 2.0_f64.sqrt()).powi(2))
                + (1.0 - 1.0 / mu_eff)
                    * 1.0_f64.min((2.0 * mu_eff - 1.0) / ((n + 2.0).powi(2) + mu_eff));
            (c_1, cmu_full * factor)
        } else {
            (c_1, c_mu)
        };
        let (c_1, c_mu) = if settings.active {
            // Hansen's active CMA-ES reserves 1e-8 headroom for the negative
            // rank-μ weights. The default path retains its historical formula.
            (c_1, c_mu.min(1.0 - c_1 - 1e-8).max(0.0))
        } else {
            (c_1, c_mu)
        };
        let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));

        // The standard O(n²)-amortization rule: postpone the O(n³)
        // decomposition for 1/(10·n·(c₁+c_μ)) generations. Small dimensions land
        // on 1 (decompose every generation); it only bites where it matters.
        // Separable mode's "decomposition" is an O(n) square root and runs every
        // generation.
        let rate = 10.0 * n * (c_1 + c_mu);
        let eigen_interval = if separable {
            1
        } else {
            interval_from_rate(rate)
        };

        let (negative_weights, weight_sum) = if settings.active {
            active_weights(lambda, mu, n, mu_eff, c_1, c_mu)
        } else {
            (Vec::new(), 1.0)
        };

        Self {
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
            eigen_interval: eigen_interval.max(1),
            negative_weights,
            weight_sum,
        }
    }
}

/// The active update's negative weights for ranks `μ…λ−1` and the resulting
/// `Σⱼ wⱼ`, per Hansen (2016), eq. 53.
///
/// The raw weights `w'ᵢ = ln((λ+1)/2) − ln i` of ranks past `μ` are zero (the
/// middle rank of an odd `λ`) or negative; the negative ones are scaled to sum
/// to `−α⁻` with
/// `α⁻ = min(1 + c₁/c_μ, 1 + 2μ⁻_eff/(μ_eff + 2), (1 − c₁ − c_μ)/(d·c_μ))`,
/// where `μ⁻_eff = (Σ w'⁻)² / Σ w'⁻²`. The third bound is the one that keeps
/// `C` positive definite. With `c_μ = 0` (`μ_eff = 1`) the rank-μ term is
/// absent and so are the negative weights.
fn active_weights(
    lambda: usize,
    mu: usize,
    n: f64,
    mu_eff: f64,
    c_1: f64,
    c_mu: f64,
) -> (Vec<f64>, f64) {
    let lambda_f = f64::from(u16::try_from(lambda).unwrap_or(u16::MAX));
    let raw: Vec<f64> = (mu + 1..=lambda)
        .map(|i| {
            let i_f = f64::from(u16::try_from(i).unwrap_or(u16::MAX));
            f64::midpoint(lambda_f, 1.0).ln() - i_f.ln()
        })
        .map(|w| w.min(0.0))
        .collect();
    let negative_sum: f64 = raw.iter().map(|w| w.abs()).sum();
    let negative_squares: f64 = raw.iter().map(|w| w * w).sum();
    if c_mu <= 0.0 || negative_sum <= 0.0 || negative_squares <= 0.0 {
        return (vec![0.0; raw.len()], 1.0);
    }
    let mu_eff_minus = negative_sum * negative_sum / negative_squares;
    let alpha_mu = 1.0 + c_1 / c_mu;
    let alpha_mu_eff = 1.0 + 2.0 * mu_eff_minus / (mu_eff + 2.0);
    let alpha_pos_def = (1.0 - c_1 - c_mu) / (n * c_mu);
    let alpha = alpha_mu.min(alpha_mu_eff).min(alpha_pos_def).max(0.0);
    let weights: Vec<f64> = raw.iter().map(|w| alpha * w / negative_sum).collect();
    let sum = 1.0 + weights.iter().sum::<f64>();
    (weights, sum)
}

/// The mutable CMA-ES state, persisted through
/// [`Scope::Sampler`](atune_core::storage::Scope).
///
/// Everything a reopened study needs to continue, and nothing that can be
/// recomputed: the learning rates ([`Constants`]) and `C^(−1/2)` are derived
/// from what is here, so they carry `#[serde(skip)]` and are rebuilt on restore.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct CmaesState {
    /// Whether the first sample has fixed the dimension.
    initialised: bool,
    /// The number of driven (continuous) dimensions.
    dim: usize,
    /// The driven parameter names, in schema order — the shape identity a
    /// restore is validated against once the live space is known.
    driven: Vec<String>,
    /// The population size `λ`.
    lambda: usize,
    /// The parent count `μ = ⌊λ/2⌋`.
    mu: usize,
    /// The number of completed generations.
    generation: u64,
    /// The distribution mean, in unit space.
    mean: Vec<f64>,
    /// The step size `σ`.
    sigma: f64,
    /// The covariance `C`, row-major `dim × dim`.
    cov: Vec<f64>,
    /// The cached eigenvector basis `B`, row-major `dim × dim`.
    basis: Vec<f64>,
    /// The cached axis scales `D` (square roots of the eigenvalues).
    scales: Vec<f64>,
    /// The step-size evolution path `p_σ`.
    p_sigma: Vec<f64>,
    /// The covariance evolution path `p_c`.
    p_c: Vec<f64>,
    /// The generation the cached decomposition was taken at.
    eigen_generation: u64,
    /// The current generation's scored offspring, in arrival order.
    population: Vec<Scored>,
    /// Still-in-flight offspring, `trial number → offspring`.
    pending: BTreeMap<u64, Offspring>,
    /// How many degenerate covariances have been reset to the identity.
    resets: u64,
    /// The opt-in settings the state was built under. Omitted from the blob
    /// when all are off, so a default blob is unchanged by their existence.
    #[serde(default, skip_serializing_if = "Settings::is_default")]
    settings: Settings,
    /// The margin's per-axis scaling `A` (`1` on a continuous axis); empty,
    /// and omitted from the blob, unless [`Cmaes::with_margin`] is on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    margin_scale: Vec<f64>,
    /// Per driven dimension, the distribution of a discrete axis under margin
    /// (`None` on a continuous one) — refreshed from the live space at every
    /// sample and every tell, never persisted.
    #[serde(skip)]
    discrete: Vec<Option<Distribution>>,
    /// `C^(−1/2)`, derived from `basis`/`scales` — never persisted.
    #[serde(skip)]
    inv_sqrt: Vec<f64>,
    /// The learning rates, derived from `(dim, lambda)` — never persisted.
    #[serde(skip)]
    constants: Option<Constants>,
}

impl CmaesState {
    /// [`CmaesState::initialise`] without a warm start, on first use only — the
    /// unit tests' shorthand for what the first sample does.
    ///
    /// Idempotent: a restored (already initialised) state skips this entirely, so
    /// a reopen keeps exactly the distribution it was handed.
    #[cfg(test)]
    fn ensure_initialised(&mut self, config: &Config, driven: &[String]) {
        if self.initialised {
            return;
        }
        self.initialise(config, driven, None);
    }

    /// Fixes the dimension, population and starting distribution — the warm
    /// start's when one is given — and the opt-in settings.
    ///
    /// Called by the first [`sample_relative`](Sampler::sample_relative) only
    /// (`initialised` is checked first), so a restored state keeps exactly the
    /// distribution it was handed.
    fn initialise(
        &mut self,
        config: &Config,
        driven: &[String],
        warm: Option<warm_start::Estimate>,
    ) {
        let dim = driven.len();
        let lambda = config
            .lambda
            .unwrap_or_else(|| default_population_size(dim))
            .clamp(MIN_POPULATION, MAX_POPULATION);
        self.dim = dim;
        self.driven = driven.to_vec();
        self.lambda = lambda;
        self.mu = (lambda / 2).max(1);
        self.generation = 0;
        self.mean = vec![0.5; dim];
        self.sigma = if config.settings.optuna_init && !config.sigma0_override {
            OPTUNA_INITIAL_SIGMA.clamp(SIGMA_MIN, SIGMA_MAX)
        } else {
            config.sigma0.clamp(SIGMA_MIN, SIGMA_MAX)
        };
        self.cov = linalg::identity(dim);
        self.basis = linalg::identity(dim);
        self.scales = vec![1.0; dim];
        self.inv_sqrt = linalg::identity(dim);
        self.p_sigma = vec![0.0; dim];
        self.p_c = vec![0.0; dim];
        self.eigen_generation = 0;
        self.population.clear();
        self.pending.clear();
        self.settings = config.settings;
        self.margin_scale = if config.settings.margin {
            vec![1.0; dim]
        } else {
            Vec::new()
        };
        self.discrete.clear();
        self.constants = Some(Constants::with_settings(dim, lambda, self.settings));
        self.initialised = true;
        if let Some(warm) = warm
            && warm.mean.len() == dim
            && warm.cov.len() == dim.saturating_mul(dim)
        {
            self.mean = warm.mean;
            self.sigma = warm.sigma.clamp(SIGMA_MIN, SIGMA_MAX);
            self.cov = warm.cov;
            self.sanitize();
            self.refresh_decomposition();
        }
    }

    /// The learning rates, rebuilding them if a restore dropped them.
    fn constants(&mut self) -> Constants {
        if self.constants.is_none() {
            self.constants = Some(Constants::with_settings(
                self.dim,
                self.lambda,
                self.settings,
            ));
        }
        self.constants
            .clone()
            .unwrap_or_else(|| Constants::with_settings(self.dim, self.lambda, self.settings))
    }

    /// Re-reads, from the live space, which driven dimensions are discrete
    /// margin axes. A no-op unless margin is on.
    fn refresh_axes(&mut self, space: &SpaceSchema) {
        if !self.settings.margin {
            return;
        }
        self.discrete = self
            .driven
            .iter()
            .map(|name| {
                space
                    .distribution(name)
                    .filter(|dist| !is_continuous(dist) && margin::is_discrete_axis(dist))
                    .cloned()
            })
            .collect();
    }

    /// The margin's axis scaling `A_i`, `1` when margin is off.
    fn axis_scale(&self, i: usize) -> f64 {
        self.margin_scale.get(i).copied().unwrap_or(1.0)
    }

    /// Rejects a live space whose driven parameters are not the ones the state
    /// was built for.
    ///
    /// This is the shape validation a restore cannot do (the framework restores
    /// before any space is known), made at the first moment the live space *is*
    /// known. Adopting a covariance over `["lr", "gamma"]` for a study that now
    /// tunes `["lr", "tau", "gamma"]` would index a two-vector with three
    /// coordinates and mean nothing even if it did not; it is reported, never
    /// guessed at.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] on any disagreement.
    fn check_shape(&self, driven: &[String]) -> Result<()> {
        if self.driven == driven && self.dim == driven.len() {
            return Ok(());
        }
        Err(Error::Sampler(format!(
            "cma-es state was built for a different search space (saved {} continuous \
             parameter(s) {:?}, this study declares {} {:?}): the covariance, the evolution \
             paths and the mean are all indexed by that list, so they describe a different \
             search. Reopen the study with the space it was created with, or start a new study",
            self.driven.len(),
            self.driven,
            driven.len(),
            driven,
        )))
    }

    /// Draws one offspring `x = clamp(m + σ·B·D·z)` from `rng`.
    fn draw_offspring(&self, rng: &mut ChaCha8Rng) -> Offspring {
        let decomposition = linalg::Decomposition {
            basis: self.basis.clone(),
            scales: self.scales.clone(),
            repaired: None,
        };
        let optuna_separable = self.settings.optuna_init && self.settings.separable && self.dim > 1;
        let attempts = if optuna_separable {
            self.dim.saturating_mul(10).saturating_add(1)
        } else {
            1
        };
        let mut last = Vec::new();
        for _ in 0..attempts {
            let z = standard_normals(rng, self.dim);
            let step = decomposition.transform(self.dim, &z);
            last = (0..self.dim)
                .map(|i| {
                    let mean = self.mean.get(i).copied().unwrap_or(0.5);
                    // `A_i = 1` off margin, and `s · 1.0` is exactly `s`.
                    self.sigma.mul_add(
                        step.get(i).copied().unwrap_or(0.0) * self.axis_scale(i),
                        mean,
                    )
                })
                .collect();
            if !optuna_separable || last.iter().all(|value| (0.0..=1.0).contains(value)) {
                break;
            }
        }
        let x = last
            .into_iter()
            .map(|value| {
                // Keep default behavior bit-identical. In opt-in mode this is
                // the fallback after bounded resampling.
                if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.5
                }
            })
            .collect();
        Offspring {
            generation: self.generation,
            x,
        }
    }

    /// Records an in-flight offspring, refusing the draw once the map is at
    /// [`MAX_PENDING`] (see that constant for why it can only bite in a
    /// pathological study).
    ///
    /// # Errors
    ///
    /// [`Error::Backpressure`] when [`MAX_PENDING`] offspring are already in
    /// flight.
    fn record_pending(&mut self, trial_number: u64, offspring: Offspring) -> Result<()> {
        if self.pending.len() >= MAX_PENDING && !self.pending.contains_key(&trial_number) {
            return Err(Error::Backpressure(format!(
                "cma-es already holds {MAX_PENDING} in-flight offspring; finish or fail some \
                 before asking for more"
            )));
        }
        self.pending.insert(trial_number, offspring);
        Ok(())
    }

    /// Admits a scored offspring and, when the generation is full, advances it.
    fn admit(&mut self, loss: f64, x: Vec<f64>) {
        self.population.push(Scored { loss, x });
        if self.population.len() >= self.lambda {
            self.advance_generation();
        }
    }

    /// The generation update: rank, recombine, cumulate, adapt.
    ///
    /// Total by construction — every fallible step has a documented recovery, so
    /// this cannot fail a trial. See the [module documentation](self) for the
    /// equations and the constants.
    fn advance_generation(&mut self) {
        let constants = self.constants();
        let dim = self.dim;
        let mut ranked = std::mem::take(&mut self.population);
        // A stable sort on a total order: equal losses keep arrival order, so a
        // flat landscape ranks deterministically instead of by sort internals.
        ranked.sort_by(|a, b| a.loss.total_cmp(&b.loss));

        // y_i = (x_i − m)/σ for the ranked offspring; y_w = Σ_{i<μ} w_i y_i.
        // Under margin the step is y_i = A⁻¹(x_i − m)/σ (Hamano et al. 2022,
        // Algorithm 1); off margin `A_i = 1` and `y / 1.0` is exactly `y`.
        let sigma = self.sigma;
        let steps: Vec<Vec<f64>> = ranked
            .iter()
            .map(|member| {
                (0..dim)
                    .map(|i| {
                        let x = member.x.get(i).copied().unwrap_or(0.5);
                        let m = self.mean.get(i).copied().unwrap_or(0.5);
                        (x - m) / sigma / self.axis_scale(i)
                    })
                    .collect()
            })
            .collect();
        let mut y_w = vec![0.0; dim];
        for (k, weight) in constants.weights.iter().enumerate() {
            let Some(step) = steps.get(k) else { continue };
            for i in 0..dim {
                if let Some(slot) = y_w.get_mut(i) {
                    *slot += weight * step.get(i).copied().unwrap_or(0.0);
                }
            }
        }

        // Mean: m ← m + c_m·σ·y_w with c_m = 1. Because Σw = 1 this is exactly
        // Σ w_i x_i, a convex combination of in-box points.
        for i in 0..dim {
            let scaled_sigma = sigma * self.axis_scale(i);
            if let Some(slot) = self.mean.get_mut(i) {
                *slot = scaled_sigma.mul_add(y_w.get(i).copied().unwrap_or(0.0), *slot);
            }
        }

        // Step-size path: p_σ ← (1−c_σ)p_σ + √(c_σ(2−c_σ)μ_eff)·C^(−1/2)·y_w.
        let c_sigma = constants.c_sigma;
        let sigma_gain = (c_sigma * (2.0 - c_sigma) * constants.mu_eff).sqrt();
        let whitened = linalg::mat_vec(&self.inv_sqrt, dim, &y_w);
        for i in 0..dim {
            if let Some(slot) = self.p_sigma.get_mut(i) {
                *slot = (1.0 - c_sigma)
                    .mul_add(*slot, sigma_gain * whitened.get(i).copied().unwrap_or(0.0));
            }
        }
        let p_sigma_norm = norm(&self.p_sigma);

        // Heaviside step: is the path length what a converging search would show?
        // The exponent is bounded so the conversion is total; past ~2^20 the
        // correction factor is 1 to every last bit anyway.
        // SepCMA increments its generation before testing h_sigma, so its
        // first update uses exponent 4. Preserve the historical exponent 2
        // unless the Optuna-compatible separable path is explicitly enabled.
        let generation_offset =
            u64::from(self.settings.optuna_init && self.settings.separable && self.dim > 1);
        let exponent = self
            .generation
            .saturating_add(1)
            .saturating_add(generation_offset)
            .saturating_mul(2)
            .min(1 << 20);
        let exponent = i32::try_from(exponent).unwrap_or(i32::MAX);
        let correction = (1.0 - (1.0 - c_sigma).powi(exponent)).sqrt();
        let n = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
        let h_sigma = if correction > 0.0
            && p_sigma_norm / correction < (1.4 + 2.0 / (n + 1.0)) * constants.chi_n
        {
            1.0
        } else {
            0.0
        };

        // Covariance path: p_c ← (1−c_c)p_c + h_σ·√(c_c(2−c_c)μ_eff)·y_w.
        let c_c = constants.c_c;
        let path_gain = h_sigma * (c_c * (2.0 - c_c) * constants.mu_eff).sqrt();
        for i in 0..dim {
            if let Some(slot) = self.p_c.get_mut(i) {
                *slot = (1.0 - c_c).mul_add(*slot, path_gain * y_w.get(i).copied().unwrap_or(0.0));
            }
        }

        // Covariance: rank-one + rank-μ, with the Heaviside variance restored.
        let delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c);
        self.cov = self.updated_covariance(&constants, &steps, delta_h);

        // Cumulative step-size adaptation.
        self.sigma *=
            ((c_sigma / constants.d_sigma) * ((p_sigma_norm / constants.chi_n) - 1.0)).exp();

        self.generation = self.generation.saturating_add(1);
        self.sanitize();

        if self.generation.saturating_sub(self.eigen_generation) >= constants.eigen_interval {
            self.refresh_decomposition();
        }
        if self.settings.margin {
            self.apply_margin();
        }
    }

    /// The covariance update `C ← decay·C + c₁·p_c p_cᵀ + c_μ·Σ wᵢ yᵢyᵢᵀ` for
    /// the ranked steps `yᵢ`, with `p_c` already updated.
    ///
    /// `decay = 1 + c₁δ_h − c₁ − c_μΣⱼwⱼ`; `Σⱼwⱼ` is exactly `1` off the active
    /// update, so the default decay is the textbook `1 + c₁δ_h − c₁ − c_μ` bit
    /// for bit. Under the active update the negative ranks join the rank-μ sum
    /// with `w°ᵢ = wᵢ·d/‖C^(−1/2)yᵢ‖²`; in separable mode only the diagonal is
    /// computed and every off-diagonal entry is zero.
    fn updated_covariance(
        &self,
        constants: &Constants,
        steps: &[Vec<f64>],
        delta_h: f64,
    ) -> Vec<f64> {
        let dim = self.dim;
        let n = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
        let decay =
            1.0 + constants.c_1 * delta_h - constants.c_1 - constants.c_mu * constants.weight_sum;
        let negative: Vec<(f64, &Vec<f64>)> = constants
            .negative_weights
            .iter()
            .enumerate()
            .filter_map(|(k, weight)| {
                let step = steps.get(self.mu + k)?;
                let whitened = linalg::mat_vec(&self.inv_sqrt, dim, step);
                let length = whitened.iter().map(|v| v * v).sum::<f64>() + ACTIVE_EPS;
                Some((weight * n / length, step))
            })
            .collect();
        let separable = self.settings.separable;
        let mut cov = vec![0.0; dim.saturating_mul(dim)];
        for i in 0..dim {
            for j in 0..dim {
                if separable && i != j {
                    // sep-CMA-ES learns the diagonal only.
                    continue;
                }
                let mut value = decay * linalg::at(&self.cov, dim, i, j);
                value += constants.c_1
                    * self.p_c.get(i).copied().unwrap_or(0.0)
                    * self.p_c.get(j).copied().unwrap_or(0.0);
                let mut rank_mu = 0.0;
                for (k, weight) in constants.weights.iter().enumerate() {
                    let Some(step) = steps.get(k) else { continue };
                    rank_mu += weight
                        * step.get(i).copied().unwrap_or(0.0)
                        * step.get(j).copied().unwrap_or(0.0);
                }
                for (weight, step) in &negative {
                    rank_mu += weight
                        * step.get(i).copied().unwrap_or(0.0)
                        * step.get(j).copied().unwrap_or(0.0);
                }
                value += constants.c_mu * rank_mu;
                if let Some(slot) = cov.get_mut(i * dim + j) {
                    *slot = value;
                }
            }
        }
        linalg::symmetrize(&mut cov, dim);
        cov
    }

    /// CMA-ES with margin's correction (see the `margin` submodule): on every
    /// discrete axis, lower-bound the probability of leaving the mean's cell by
    /// `α = 1/(d·λ)`, moving the mean and the axis scaling `A` with `σ` and `C`
    /// fixed.
    ///
    /// A no-op on a continuous axis, and on every axis when the live space has
    /// not been seen yet (`discrete` empty, e.g. straight after a restore with
    /// no tell or sample in between — the tell path refreshes it first).
    fn apply_margin(&mut self) {
        let dim = self.dim;
        let d_lambda = dim.saturating_mul(self.lambda).max(1);
        let alpha = 1.0 / f64::from(u32::try_from(d_lambda).unwrap_or(u32::MAX));
        for i in 0..dim {
            let Some(Some(dist)) = self.discrete.get(i) else {
                continue;
            };
            let Some(&mean) = self.mean.get(i) else {
                continue;
            };
            let Some(limits) = margin::cell_limits(dist, mean) else {
                continue;
            };
            let variance = linalg::at(&self.cov, dim, i, i);
            if !(variance.is_finite() && variance > 0.0) {
                continue;
            }
            let base_sd = self.sigma * variance.sqrt();
            let corrected = margin::correct(mean, base_sd, self.axis_scale(i), alpha, limits);
            if let Some(slot) = self.mean.get_mut(i) {
                *slot = corrected.mean;
            }
            if let Some(slot) = self.margin_scale.get_mut(i) {
                *slot = corrected.scale;
            }
        }
        self.sanitize();
    }

    /// Recomputes `B`, `D` and `C^(−1/2)`, repairing or resetting a degenerate
    /// covariance rather than propagating one.
    fn refresh_decomposition(&mut self) {
        if self.settings.separable {
            self.refresh_diagonal();
            return;
        }
        let dim = self.dim;
        linalg::symmetrize(&mut self.cov, dim);
        if let Some(decomposition) = linalg::decompose(&self.cov, dim) {
            if let Some(repaired) = decomposition.repaired {
                self.cov = repaired;
            }
            self.basis = decomposition.basis;
            self.scales = decomposition.scales;
            self.inv_sqrt = linalg::inv_sqrt(&self.basis, &self.scales, dim);
        } else {
            // The documented recovery: the covariance has stopped meaning
            // anything, so it goes back to the identity while the mean, the step
            // size and the generation counter — all still meaningful — are kept.
            // Counted so it is observable.
            self.cov = linalg::identity(dim);
            self.basis = linalg::identity(dim);
            self.scales = vec![1.0; dim];
            self.inv_sqrt = linalg::identity(dim);
            self.p_c = vec![0.0; dim];
            self.p_sigma = vec![0.0; dim];
            self.resets = self.resets.saturating_add(1);
        }
        self.eigen_generation = self.generation;
    }

    /// Separable mode's decomposition: `B = I`, `D = √diag(C)`, with the same
    /// spectrum floor and reset-to-identity recovery as the full one. The
    /// `largest / MAX_CONDITION` diagonal floor is a port safety guard absent
    /// from `_sepcma.py`; it is inactive for well-conditioned covariances.
    /// Off-diagonal entries are zeroed, so `C` is diagonal by invariant.
    fn refresh_diagonal(&mut self) {
        let dim = self.dim;
        let mut diagonal: Vec<f64> = (0..dim).map(|i| linalg::at(&self.cov, dim, i, i)).collect();
        let largest = diagonal.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if dim == 0 || !linalg::all_finite(&diagonal) || !largest.is_finite() || largest <= 0.0 {
            self.cov = linalg::identity(dim);
            self.basis = linalg::identity(dim);
            self.scales = vec![1.0; dim];
            self.inv_sqrt = linalg::identity(dim);
            self.p_c = vec![0.0; dim];
            self.p_sigma = vec![0.0; dim];
            self.resets = self.resets.saturating_add(1);
        } else {
            let floor = largest / linalg::MAX_CONDITION;
            for value in &mut diagonal {
                *value = value.max(floor);
            }
            let mut cov = vec![0.0; dim.saturating_mul(dim)];
            for (i, value) in diagonal.iter().enumerate() {
                if let Some(slot) = cov.get_mut(i * dim + i) {
                    *slot = *value;
                }
            }
            self.cov = cov;
            self.basis = linalg::identity(dim);
            self.scales = diagonal.iter().map(|v| v.sqrt()).collect();
            self.inv_sqrt = linalg::inv_sqrt(&self.basis, &self.scales, dim);
        }
        self.eigen_generation = self.generation;
    }

    /// Restores the invariant that **every** persisted float is finite, `σ` is
    /// positive, the mean is in the box and the cached decomposition is usable.
    ///
    /// This is the structural half of the "no non-finite float in a state blob"
    /// trap: the arithmetic half is refusing a non-finite
    /// loss in [`after_trial`](Sampler::after_trial), which keeps `NaN` out of
    /// the equations in the first place. Together they make a `null` in the JSON
    /// payload unreachable rather than unlikely.
    fn sanitize(&mut self) {
        let dim = self.dim;
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            self.sigma = DEFAULT_INITIAL_SIGMA;
        }
        self.sigma = self.sigma.clamp(SIGMA_MIN, SIGMA_MAX);

        for value in &mut self.mean {
            *value = if value.is_finite() {
                value.clamp(0.0, 1.0)
            } else {
                0.5
            };
        }
        if self.mean.len() != dim {
            self.mean.resize(dim, 0.5);
        }

        for path in [&mut self.p_sigma, &mut self.p_c] {
            if path.len() != dim || !linalg::all_finite(path) {
                *path = vec![0.0; dim];
            }
        }

        if self.cov.len() != dim.saturating_mul(dim) || !linalg::all_finite(&self.cov) {
            self.cov = linalg::identity(dim);
            self.basis = linalg::identity(dim);
            self.scales = vec![1.0; dim];
            self.inv_sqrt = linalg::identity(dim);
            self.resets = self.resets.saturating_add(1);
        }
        if self.basis.len() != dim.saturating_mul(dim)
            || !linalg::all_finite(&self.basis)
            || self.scales.len() != dim
            || !linalg::all_finite(&self.scales)
            || self.scales.iter().any(|s| *s <= 0.0)
        {
            self.basis = linalg::identity(dim);
            self.scales = vec![1.0; dim];
            self.inv_sqrt = linalg::identity(dim);
        }
        if self.inv_sqrt.len() != dim.saturating_mul(dim) || !linalg::all_finite(&self.inv_sqrt) {
            self.inv_sqrt = linalg::inv_sqrt(&self.basis, &self.scales, dim);
        }
        self.population.retain(|member| member.loss.is_finite());
        if self.settings.margin {
            if self.margin_scale.len() != dim {
                self.margin_scale = vec![1.0; dim];
            }
            for value in &mut self.margin_scale {
                *value = if value.is_finite() && *value > 0.0 {
                    *value
                } else {
                    1.0
                };
            }
        } else if !self.margin_scale.is_empty() {
            self.margin_scale.clear();
        }
    }

    /// Whether this state carries nothing at all — the shape
    /// [`CmaesState::default`] has, and the only shape an `initialised: false`
    /// blob may have.
    fn is_blank(&self) -> bool {
        self.dim == 0
            && self.lambda == 0
            && self.mu == 0
            && self.driven.is_empty()
            && self.mean.is_empty()
            && self.cov.is_empty()
            && self.basis.is_empty()
            && self.scales.is_empty()
            && self.p_sigma.is_empty()
            && self.p_c.is_empty()
            && self.population.is_empty()
            && self.pending.is_empty()
            && self.settings.is_default()
            && self.margin_scale.is_empty()
    }

    /// Validates a decoded blob before it is adopted.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] with a message naming the failed check.
    fn validate(&mut self, config: &Config) -> Result<()> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));

        // The dimension is checked **before** anything else, including the
        // uninitialised early return below. It is the number every allocation
        // this state implies is sized from — `restore_state` rebuilds
        // `C^(-1/2)` at `dim²` floats through an O(dim³) loop the moment
        // `validate` returns — so a blob that skipped this check could abort the
        // process from an attacker-supplied integer. That is exactly the trap
        // the DEHB review closed for the initialised path and it used to
        // reappear here through the early return.
        if dim > MAX_DIMENSION || (self.initialised && dim == 0) {
            return fail(&format!("dimension {dim} is outside 1..={MAX_DIMENSION}"));
        }
        if !self.initialised {
            // A blob written before the first sample carries no distribution —
            // so it must carry nothing at all. A blob whose `initialised` flag
            // disagrees with its contents is not a state this sampler ever
            // wrote, and the flag is the one field that decides whether the
            // rest is checked; trusting it to be honest about a payload it
            // contradicts is how "there is nothing to check" turns into
            // "nothing was checked".
            if !self.is_blank() {
                return fail(
                    "an uninitialised state must be blank (no dimension, no population, no \
                     mean, no covariance, no basis, no scales, no paths and nothing in \
                     flight), but this one carries a distribution it claims not to have",
                );
            }
            return Ok(());
        }
        if self.driven.len() != dim {
            return fail(&format!(
                "{} driven parameter name(s) for {dim} dimension(s)",
                self.driven.len()
            ));
        }
        if !(MIN_POPULATION..=MAX_POPULATION).contains(&self.lambda) {
            return fail(&format!(
                "population size {} is outside {MIN_POPULATION}..={MAX_POPULATION}",
                self.lambda
            ));
        }
        if self.mu == 0 || self.mu > self.lambda || self.mu != (self.lambda / 2).max(1) {
            return fail(&format!(
                "parent count {} does not match floor({}/2)",
                self.mu, self.lambda
            ));
        }
        if let Some(configured) = config.lambda
            && configured != self.lambda
        {
            return fail(&format!(
                "population size {} was saved under a sampler configured for {configured}; the \
                 weights, mu_eff and every learning rate derive from it, so the two are \
                 different searches",
                self.lambda
            ));
        }
        if self.settings != config.settings {
            return fail(&format!(
                "the state was saved under settings {:?} but this sampler is configured with \
                 {:?}; active weights, separable mode, margin and Optuna initialization each define a different \
                 search, so the saved distribution does not describe this one",
                self.settings, config.settings
            ));
        }
        if self.eigen_generation > self.generation {
            return fail(&format!(
                "the cached eigendecomposition is stamped at generation {} but only {} \
                 generation(s) have completed: the lazy-update rule refreshes when \
                 `generation - eigen_generation >= interval`, and that saturating \
                 difference is zero until the counter catches up — at u64::MAX it never \
                 does, so `B`, `D` and `C^(-1/2)` would describe the restored covariance \
                 for the rest of the search while `C` itself kept moving",
                self.eigen_generation, self.generation
            ));
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return fail(&format!(
                "step size {} is not finite and positive",
                self.sigma
            ));
        }
        self.validate_shapes()?;
        self.validate_settings_shapes()?;
        self.constants = Some(Constants::with_settings(dim, self.lambda, self.settings));
        Ok(())
    }

    /// The shape checks the opt-in settings add: margin's axis scaling has one
    /// finite positive entry per dimension (and is absent off margin), and a
    /// separable state's covariance is diagonal with `B = I`.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] with a message naming the failed check.
    fn validate_settings_shapes(&self) -> Result<()> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));
        if self.settings.margin {
            if self.margin_scale.len() != dim {
                return fail(&format!(
                    "margin_scale has {} entries for {dim} dimension(s)",
                    self.margin_scale.len()
                ));
            }
            if self
                .margin_scale
                .iter()
                .any(|a| !a.is_finite() || *a <= 0.0)
            {
                return fail("a margin axis scale is not finite and strictly positive");
            }
        } else if !self.margin_scale.is_empty() {
            return fail("margin_scale is present but margin is off");
        }
        if self.settings.separable {
            for i in 0..dim {
                for j in 0..dim {
                    if i != j && linalg::at(&self.cov, dim, i, j) != 0.0 {
                        return fail("a separable covariance has a non-zero off-diagonal entry");
                    }
                }
            }
            if self.basis != linalg::identity(dim) {
                return fail("a separable state's basis is not the identity");
            }
        }
        Ok(())
    }

    /// The half of [`CmaesState::validate`] that checks every persisted vector
    /// and matrix against the (already bounded) dimension.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] with a message naming the failed check.
    fn validate_shapes(&self) -> Result<()> {
        let dim = self.dim;
        let fail = |what: &str| Err(Error::Sampler(format!("cma-es state is invalid: {what}")));

        for (what, vector) in [
            ("mean", &self.mean),
            ("p_sigma", &self.p_sigma),
            ("p_c", &self.p_c),
            ("scales", &self.scales),
        ] {
            if vector.len() != dim {
                return fail(&format!(
                    "{what} has {} entries for {dim} dimension(s)",
                    vector.len()
                ));
            }
            if !linalg::all_finite(vector) {
                return fail(&format!("{what} carries a non-finite entry"));
            }
        }
        if self.scales.iter().any(|s| *s <= 0.0) {
            return fail("an axis scale is not strictly positive");
        }
        let square = dim.saturating_mul(dim);
        for (what, matrix) in [("covariance", &self.cov), ("basis", &self.basis)] {
            if matrix.len() != square {
                return fail(&format!(
                    "{what} has {} entries for a {dim}x{dim} matrix",
                    matrix.len()
                ));
            }
            if !linalg::all_finite(matrix) {
                return fail(&format!("{what} carries a non-finite entry"));
            }
        }
        if self.population.len() > self.lambda {
            return fail(&format!(
                "{} scored offspring for a population of {}",
                self.population.len(),
                self.lambda
            ));
        }
        for member in &self.population {
            if member.x.len() != dim || !linalg::all_finite(&member.x) || !member.loss.is_finite() {
                return fail("a scored offspring is malformed");
            }
        }
        if self.pending.len() > MAX_PENDING {
            return fail(&format!(
                "{} in-flight offspring exceeds the {MAX_PENDING} cap",
                self.pending.len()
            ));
        }
        for offspring in self.pending.values() {
            if offspring.x.len() != dim || !linalg::all_finite(&offspring.x) {
                return fail("an in-flight offspring is malformed");
            }
        }
        Ok(())
    }
}

/// `max(1, ⌊1/rate⌋)`, the lazy-eigendecomposition interval in generations.
///
/// The result is clamped to `[1, MAX_EIGEN_INTERVAL]` before the conversion, so
/// the cast is provably in range and a `rate` of zero, a negative one or a
/// non-finite one all fall back to "decompose every generation" rather than
/// producing a nonsense interval.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped into [1, MAX_EIGEN_INTERVAL] and floored first, \
              so the conversion is exact and non-negative"
)]
fn interval_from_rate(rate: f64) -> u64 {
    if !rate.is_finite() || rate <= 0.0 {
        return 1;
    }
    let raw = (1.0 / rate).floor();
    if !raw.is_finite() || raw < 1.0 {
        return 1;
    }
    raw.min(MAX_EIGEN_INTERVAL) as u64
}

/// The Euclidean length of a vector.
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[cfg(test)]
mod optin_tests;
#[cfg(test)]
mod tests;
