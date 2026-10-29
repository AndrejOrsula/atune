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
//!   parameters, `c₁` uses the reference rank-one rate and `c_μ` is
//!   `SepCMA`'s base rate
//!   `2/(μ_eff(d + √2)²) + (1 − 1/μ_eff)·min(1, (2μ_eff − 1)/((d + 2)² + μ_eff))`
//!   multiplied by `(d + 2)/3` (Ros & Hansen 2008); at `d = 1` the factor is
//!   `1`. [`MAX_DIMENSION`] still applies, because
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
//!    non-finite `f64` as `null`, which restores as garbage, and the generic
//!  `StateBlob::encode` guard refuses such a state outright, failing
//!    the snapshot. A non-finite objective is refused before it can reach the
//!    arithmetic, and `CmaesState::sanitize` runs after every mutation, so the
//!    covariance, both paths and `σ` are finite by invariant.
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
