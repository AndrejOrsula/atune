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
//! `atune_core` is the wasm-clean, tiny-floor crate (
//! "heavy/optional pieces live behind features of the `atune` facade, not in
//! core: `gp` and `cmaes` … gated because they pull `faer`"). Putting CMA-ES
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
//! Only the **positive** half of the weight vector is used: this is textbook
//! CMA-ES, not active (aCMA) CMA-ES. Negative weights are a genuine
//! improvement on many problems, but they need the extra positive-definiteness
//! rescaling of the non-selected steps, and shipping that untested would be a
//! second algorithm hiding inside this one. Recorded as a deliberate omission,
//! not an oversight.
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
//! is a different algorithm (CMA-ES *with margin*, Hamano et al. 2022). So:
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

/// The default initial step size `σ₀`, in unit-hypercube coordinates.
///
/// Hansen's rule of thumb is "about a quarter of the search interval"; the
/// interval here is `[0, 1]` in every driven coordinate by construction, so
/// `0.2` is that rule with a little room to spare. The whole box lies within
/// `±2.5σ₀` of the initial mean, so the first generation covers it without
/// wasting most of its draws on the clamp.
pub const DEFAULT_INITIAL_SIGMA: f64 = 0.2;

/// The largest number of CMA-ES-driven dimensions a space may declare.
///
/// CMA-ES is `O(d²)` in state and `O(d³)` per eigendecomposition, and the study
/// loop rewrites the whole state blob after **every** trial — the exact shape of
/// defect a review caught in DEHB, where a realistic ladder built a
/// 679 KiB blob per trial. At the cap the blob holds `2·d² + d` floats
/// (≈ 8.3 k numbers, well under a megabyte of JSON); above it, full CMA-ES is
/// the wrong algorithm and the answer is a diagonal variant (sep-CMA-ES,
/// VD-CMA), not a bigger blob. A space with more driven dimensions is refused
/// with [`Error::Sampler`] rather than quietly accepted.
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

/// The state blob producer tag.
const STATE_KIND: &str = "cmaes";
/// The state blob schema version.
const STATE_VERSION: u32 = 1;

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
#[derive(Debug, Clone, Copy, PartialEq)]
struct Config {
    /// The initial step size `σ₀`.
    sigma0: f64,
    /// An explicit population size, or `None` for
    /// [`default_population_size`].
    lambda: Option<usize>,
}

impl Default for Cmaes {
    /// [`Cmaes::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Cmaes {
    /// A CMA-ES sampler with the standard defaults: `σ₀ = `
    /// [`DEFAULT_INITIAL_SIGMA`], `λ = `[`default_population_size`]`(d)`, the
    /// mean at the centre of the unit hypercube and `C = I`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: Config {
                sigma0: DEFAULT_INITIAL_SIGMA,
                lambda: None,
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
        }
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

    /// The configured initial step size `σ₀`.
    #[must_use]
    pub const fn initial_sigma(&self) -> f64 {
        self.config.sigma0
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

    /// The driven (continuous) parameter names of `space`, in schema order,
    /// validated against the dimension cap.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the space has no continuous dimension at all, or
    /// more than [`MAX_DIMENSION`] of them.
    fn driven_names(space: &SpaceSchema) -> Result<Vec<String>> {
        let names: Vec<String> = space
            .iter()
            .filter(|spec| is_continuous(spec.distribution()))
            .map(|spec| spec.name().to_owned())
            .collect();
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
    /// lock is poisoned. [`Error::InvalidSpace`] if a declared distribution is
    /// malformed.
    fn sample_relative(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut assignment = Assignment::new();
        if space.is_empty() {
            return Ok(assignment);
        }
        let driven = Self::driven_names(space)?;

        let offspring = {
            let mut state = self.lock_state()?;
            state.ensure_initialised(&self.config, &driven);
            state.check_shape(&driven)?;
            let mut rng = rng_from_seed(seed_for_name(trial.sampler_seed, STATE_KIND));
            let offspring = state.draw_offspring(&mut rng);
            state.record_pending(trial.number.get(), offspring.clone())?;
            offspring
        };

        let mut next = 0usize;
        for spec in space {
            let value = if is_continuous(spec.distribution()) {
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
        Ok(Some(StateBlob::encode(STATE_KIND, STATE_VERSION, &*state)?))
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
    /// recorded `λ` matches an explicitly configured one. The one thing that
    /// cannot be checked here is the identity of the **driven parameters**,
    /// because the framework restores state before any space is known; that
    /// check runs at the first
    /// [`sample_relative`](Sampler::sample_relative) instead, and is equally a
    /// typed [`Error::Sampler`].
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the blob is not a CMA-ES blob of the expected
    /// version, fails any structural check, contradicts an explicitly configured
    /// population size, or the lock is poisoned.
    /// [`Error::Storage`] if the payload cannot be
    /// decoded at all.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        if !blob.is(STATE_KIND, STATE_VERSION) {
            return Err(Error::Sampler(format!(
                "cma-es cannot restore a {}/v{} state blob (expected \
                 {STATE_KIND}/v{STATE_VERSION})",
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
}

impl Constants {
    /// Derives every constant from the dimension and population size, exactly as
    /// tabulated in the [module documentation](self).
    fn new(dim: usize, lambda: usize) -> Self {
        // Both are capped (`MAX_DIMENSION`, `MAX_POPULATION`), so `u16` holds
        // them and the conversion to `f64` is exact and lossless.
        let n = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
        let lambda = lambda.clamp(MIN_POPULATION, MAX_POPULATION);
        let lambda_f = f64::from(u16::try_from(lambda).unwrap_or(u16::MAX));
        let mu = (lambda / 2).max(1);

        // w'_i = ln((λ+1)/2) − ln i, then normalized to sum to 1.
        let raw: Vec<f64> = (1..=mu)
            .map(|i| {
                let i_f = f64::from(u16::try_from(i).unwrap_or(u16::MAX));
                f64::midpoint(lambda_f, 1.0).ln() - i_f.ln()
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

        let c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0);
        let d_sigma = 1.0 + c_sigma + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0);
        let c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n);
        // α_cov = 2 throughout, as in the tutorial and the reference.
        let c_1 = 2.0 / ((n + 1.3).powi(2) + mu_eff);
        let c_mu =
            (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0).powi(2) + mu_eff));
        let c_mu = c_mu.max(0.0);
        let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));

        // The standard O(n²)-amortization rule: postpone the O(n³)
        // decomposition for 1/(10·n·(c₁+c_μ)) generations. Small dimensions land
        // on 1 (decompose every generation); it only bites where it matters.
        let rate = 10.0 * n * (c_1 + c_mu);
        let eigen_interval = interval_from_rate(rate);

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
        }
    }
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
    /// `C^(−1/2)`, derived from `basis`/`scales` — never persisted.
    #[serde(skip)]
    inv_sqrt: Vec<f64>,
    /// The learning rates, derived from `(dim, lambda)` — never persisted.
    #[serde(skip)]
    constants: Option<Constants>,
}

impl CmaesState {
    /// Fixes the dimension, population and starting distribution on first use.
    ///
    /// Idempotent: a restored (already initialised) state skips this entirely, so
    /// a reopen keeps exactly the distribution it was handed.
    fn ensure_initialised(&mut self, config: &Config, driven: &[String]) {
        if self.initialised {
            return;
        }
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
        self.sigma = config.sigma0.clamp(SIGMA_MIN, SIGMA_MAX);
        self.cov = linalg::identity(dim);
        self.basis = linalg::identity(dim);
        self.scales = vec![1.0; dim];
        self.inv_sqrt = linalg::identity(dim);
        self.p_sigma = vec![0.0; dim];
        self.p_c = vec![0.0; dim];
        self.eigen_generation = 0;
        self.population.clear();
        self.pending.clear();
        self.constants = Some(Constants::new(dim, lambda));
        self.initialised = true;
    }

    /// The learning rates, rebuilding them if a restore dropped them.
    fn constants(&mut self) -> Constants {
        if self.constants.is_none() {
            self.constants = Some(Constants::new(self.dim, self.lambda));
        }
        self.constants
            .clone()
            .unwrap_or_else(|| Constants::new(self.dim, self.lambda))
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
        let z = standard_normals(rng, self.dim);
        let decomposition = linalg::Decomposition {
            basis: self.basis.clone(),
            scales: self.scales.clone(),
            repaired: None,
        };
        let step = decomposition.transform(self.dim, &z);
        let x = (0..self.dim)
            .map(|i| {
                let mean = self.mean.get(i).copied().unwrap_or(0.5);
                let value = self
                    .sigma
                    .mul_add(step.get(i).copied().unwrap_or(0.0), mean);
                // `NaN.clamp` is `NaN`, so the finiteness test comes first. The
                // sanitized state makes this unreachable; it is here so that no
                // future change can leak a `NaN` into a parameter value.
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
        let sigma = self.sigma;
        let steps: Vec<Vec<f64>> = ranked
            .iter()
            .map(|member| {
                (0..dim)
                    .map(|i| {
                        let x = member.x.get(i).copied().unwrap_or(0.5);
                        let m = self.mean.get(i).copied().unwrap_or(0.5);
                        (x - m) / sigma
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
            if let Some(slot) = self.mean.get_mut(i) {
                *slot = sigma.mul_add(y_w.get(i).copied().unwrap_or(0.0), *slot);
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
        let exponent = self
            .generation
            .saturating_add(1)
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
        let decay = 1.0 + constants.c_1 * delta_h - constants.c_1 - constants.c_mu;
        let mut cov = vec![0.0; dim.saturating_mul(dim)];
        for i in 0..dim {
            for j in 0..dim {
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
                value += constants.c_mu * rank_mu;
                if let Some(slot) = cov.get_mut(i * dim + j) {
                    *slot = value;
                }
            }
        }
        linalg::symmetrize(&mut cov, dim);
        self.cov = cov;

        // Cumulative step-size adaptation.
        self.sigma *=
            ((c_sigma / constants.d_sigma) * ((p_sigma_norm / constants.chi_n) - 1.0)).exp();

        self.generation = self.generation.saturating_add(1);
        self.sanitize();

        if self.generation.saturating_sub(self.eigen_generation) >= constants.eigen_interval {
            self.refresh_decomposition();
        }
    }

    /// Recomputes `B`, `D` and `C^(−1/2)`, repairing or resetting a degenerate
    /// covariance rather than propagating one.
    fn refresh_decomposition(&mut self) {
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
        self.constants = Some(Constants::new(dim, self.lambda));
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
mod tests;
