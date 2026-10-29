//! CARBS — Cost-Aware pareto-Regional Bayesian Search, a **cost-aware**
//! Bayesian-optimization
//! [`Sampler`](atune_core::sampler::Sampler) in the facade behind the `carbs` feature (which implies `gp`).
//!
//! CARBS (Fetterman et al. 2023) is Bayesian optimization that treats **cost** as
//! a first-class objective. Where [`GpEi`](crate::gp::GpEi) chases the single best
//! performance a posterior can reach, CARBS asks a different question — *how much
//! performance can I buy per unit cost?* — and searches the cost-vs-performance
//! Pareto frontier for the point that most improves it. On a tuning problem where
//! high performance is expensive but a good-enough configuration is cheap, that is
//! the difference between burning the budget on the expensive optimum and finding
//! the efficient one.
//!
//! # The cost convention: cost is a declared objective
//!
//! A CARBS study is **two-objective**: `directions = [<performance>, Minimize]`.
//! The sampler reads
//!
//! - <code>values[[PERF_INDEX]]</code> (default `0`) — **performance**, optimized in the
//!   study's declared direction (either [`Minimize`](atune_core::study::Direction::Minimize) or
//!   [`Maximize`](atune_core::study::Direction::Maximize)); and
//! - <code>values[[COST_INDEX]]</code> (default `1`) — **cost**, a user-returned scalar
//!   the study **minimizes**: wall-clock seconds, FLOPs, dollars — whatever the
//!   objective reports. It is a *value the user returns*, exactly as CARBS's
//!   `ObservationInParam.cost` is, and deliberately **not** measured from the
//!   trial's own wall-clock: a clock-derived cost would break the determinism
//!   contract and be meaningless under
//!   [`ManualClock`](atune_core::clock::ManualClock).
//!
//! [`Carbs::with_cost_objective`] swaps which index is the cost. The convention is
//! validated in [`infer_relative_space`](atune_core::sampler::Sampler::infer_relative_space): a study
//! that does not declare exactly two objectives, or whose cost objective is not
//! [`Minimize`](atune_core::study::Direction::Minimize), is refused with [`Error::Sampler`](atune_core::error::Error::Sampler) rather
//! than silently optimizing the wrong thing. Reusing the multi-objective
//! `values`/`directions`/[`pareto`](atune_core::pareto) seams this way is what
//! lets CARBS be a pure facade sampler with **zero** core change.
//!
//! # Where it lives, and why
//!
//! In the **facade**, behind the `carbs` feature — never in `atune_core`, exactly
//! like [`GpEi`](crate::gp::GpEi), [`Cmaes`](crate::cmaes::Cmaes) and
//! [`Pb2`](crate::pb2::Pb2). Browser-specific dependencies stay outside `atune_core`.
//! CARBS reuses the `gp`
//! feature's [`Gp`](crate::gp::Gp) (the `faer` Cholesky, the Matérn-5/2 kernel and
//! the numerically-stable [`logEI`](crate::gp::log_ei)) for all three of its
//! Gaussian processes, so it pulls **no new dependency** and `atune_core` never
//! gains a `faer` edge in any feature combination — the wasm gate stays green by
//! construction.
//!
//! # The three Gaussian processes (following `carbs.py`/`model.py`)
//!
//! Everything happens in the transform layer's **unit hypercube** `[0, 1]^d` (as
//! every model-based sampler here does): each driven parameter is mapped there
//! with [`Distribution::to_unit`], so one kernel covers every kind, and the winner
//! is mapped back with [`Distribution::from_unit`], always landing on a legal
//! support point. From the [`completed`](atune_core::study::StudyView::completed) (feasible,
//! finite-performance, positive-cost) trials CARBS fits:
//!
//! 1. a **performance GP** over oriented performance (higher is better);
//! 2. a **log-cost GP** over `log(cost)` — the cost is log-transformed
//!    (guarding non-positive cost) and standardized inside the [`Gp`](crate::gp::Gp), as CARBS
//!    models `log(cost)`; and
//! 3. a **1-D per-cost baseline GP** mapping `log-cost → oriented performance`,
//!    fit on the trials of the **Pareto frontier** of the 2-D `(performance,
//!    cost)` points ([`pareto_front_indices`]). This is the "best performance the
//!    search has already reached at each cost" surrogate the acquisition improves
//!    against.
//!
//! The cost-blind ablation ([`Carbs::with_cost_aware`] set to `false`) reads
//! neither cost model, so it fits only the performance GP.
//!
//! The performance and cost GPs use the configured hyperparameter source
//! ([`HyperFit`](crate::gp::HyperFit), default the deterministic closed-form median heuristic); the 1-D
//! baseline always uses the closed-form heuristic (it is cheap and needs no
//! seed). Every fit is a pure function of the data (and, under
//! [`HyperFit::Mle`](crate::gp::HyperFit), the trial seed), so the whole model is
//! deterministic.
//!
//! # The acquisition
//!
//! Gaussian-ball local search around the frontier, scored by Expected Improvement
//! over the per-cost baseline — see [`expected_improvement`] and the acquisition
//! submodule. In one line: draw candidates
//! `θ ~ clamp(frontier point + N(0, r²·I))` from a seeded [`ChaCha8Rng`], score
//! each by `EI(μ = perf GP mean, σ, best_mu = baseline GP at the candidate's
//! predicted log-cost, clamped to the frontier's log-cost range as the
//! reference clamps it) × ball-weight`, and take the argmax. The success-GP factor
//! and the cost-quantile clamp of the reference are **deferred in v1** (named
//! below).
//!
//! # v1 scope
//!
//! - **Continuous and integer** parameters are driven by the model
//!   ([`Distribution::Float`] and [`Distribution::Int`], log-scaled or not; integers
//!   are handled by
//!   [`from_unit`](atune_core::space::Distribution::from_unit)'s rounding, exactly as
//!   CARBS rounds). **Categoricals and booleans are not modeled** — CARBS is a
//!   real-valued search (`carbs.py:91-93`); each is drawn independently with the
//!   built-in [`Random`](atune_core::sampler::Random) keyed on `(seed, name)`, the same fallback
//!   [`Cmaes`](crate::cmaes::Cmaes) uses. A space with **no** driven dimension is
//!   refused with [`Error::Sampler`](atune_core::error::Error::Sampler).
//! - **Failed trials are excluded** from the GPs (a success-probability GP — the
//!   reference's fourth model — is deferred to a v-next; its acquisition factor is
//!   a constant `1` here).
//! - The **cost-quantile clamp** (`carbs.py:504-529`, biasing exploration toward
//!   higher cost) is deferred; the exploration bias `ξ` is `0` by default.
//!
//! # Determinism
//!
//! CARBS is **stateless-by-recomputation**, like [`GpEi`](crate::gp::GpEi): it
//! keeps no hidden mutable state, refits its GPs from the [`StudyView`](atune_core::study::StudyView)'s
//! completed trials on every decision, and [`state`](atune_core::sampler::Sampler::state) returns
//! `None`. It is **history-dependent** (what it samples depends on which trials
//! have completed), so it does **not** get the trial-number-indexed promise of
//! the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/).
//! The only randomness is the acquisition's
//! Gaussian-ball candidate set, seeded from the trial's
//! [`sampler_seed`](atune_core::trial::TrialMeta::sampler_seed) (never ambient
//! entropy), so it gets
//!
//! - **single-worker + fixed seed → fully reproducible** (tested), and
//! - **parallel → replayable, not pre-determined**.
//!
//! [`Distribution::to_unit`]: atune_core::space::Distribution::to_unit
//! [`Distribution::from_unit`]: atune_core::space::Distribution::from_unit
//! [`from_unit`]: atune_core::space::Distribution::from_unit
//! [`Distribution::Float`]: atune_core::space::Distribution::Float
//! [`Distribution::Int`]: atune_core::space::Distribution::Int
//! [`pareto_front_indices`]: atune_core::pareto::pareto_front_indices
//! [`ChaCha8Rng`]: rand_chacha::ChaCha8Rng

mod acquisition;
mod sampler;

pub use acquisition::expected_improvement;
pub use sampler::{
    COST_INDEX, Carbs, DEFAULT_CANDIDATES_PER_ORIGIN, DEFAULT_SEARCH_RADIUS,
    MAX_CANDIDATES_PER_ORIGIN, MAX_TRAIN, MIN_WARMUP, PERF_INDEX, log_cost,
};
