//! PB2 — Population-Based Bandit, the first **facade** [`Scheduler`](atune_core::scheduler::Scheduler).
//!
//! PB2 (Parker-Holder et al. 2020) is a time-varying **GP-bandit** variant of
//! [`Pbt`](atune_core::scheduler::Pbt). It keeps PBT's whole population skeleton —
//! at a fixed interval an **underperformer** exploits a **top performer** (copies
//! its checkpoint via a [`Decision::Fork`](atune_core::scheduler::Decision::Fork)) and **explores** (perturbs the copied
//! *scalar* hyperparameters) — and replaces exactly one thing: PBT's **random**
//! multiplicative perturbation becomes the perturbation that **maximizes a
//! time-varying GP-UCB acquisition**. Where PBT flips a coin (×0.8 or ×1.2), PB2
//! fits a Gaussian process to the population's `(time, hyperparameter) →
//! improvement` history and *chooses* the next hyperparameter by trading its
//! modelled payoff against its uncertainty — so it needs far fewer wasted
//! wrong-direction perturbations to track a moving optimum.
//!
//! # Why a bespoke GP, and where PB2 lives
//!
//! In the **facade**, behind the `pb2` feature (which implies `gp`), never in
//! `atune_core` — exactly like [`GpEi`](crate::gp::GpEi) and
//! [`Cmaes`](crate::cmaes::Cmaes), and for the same reason: the GP's Cholesky
//! pulls [`faer`], the heaviest edge in the graph, and `atune_core` must stay tiny
//! and `wasm32`-clean in **every** feature combination, preserving the
//! browser-compatible core dependency set.
//! PB2 reuses the `gp` feature's `faer` Cholesky but needs its own
//! [`TvGp`]: [`GpEi`](crate::gp::GpEi)'s GP is hard-wired to a
//! *stationary* Matérn kernel and cannot express the temporal forgetting factor a
//! non-stationary bandit needs.
//!
//! # The model — what `t`, `θ` and `y` are (following `pb2.py`)
//!
//! PB2's `explore()` models the **per-unit-time improvement** a configuration
//! earned as a function of the training time and the configuration:
//! `df['y'] = Δreward / Δt`, `X = [T, hyperparams]`. atune runs a PBT population as
//! a **chain of forked trials** ([population-based
//! training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)), so a *lineage*
//! plays the role of one long-running Ray trial and the improvement is read
//! **along the lineage**: for a trial `c` with parent `p`, the observation is
//!
//! - `θ` = `c`'s scalar hyperparameters in the `[0, 1]^d` unit hypercube;
//! - `t` = `c`'s report step (the training time), normalized to the observed span;
//! - `y` = `(oriented(v_c) − oriented(v_p)) / (t_c − t_p)` — the improvement rate,
//!   oriented so *higher is better* for either [`Direction`](atune_core::study::Direction), from `c`'s latest
//!   report `(t_c, v_c)` and `p`'s report at the fork `(t_p, v_p)` (its latest
//!   report before `c`'s first: `p` may keep training after the fork).
//!
//! Roots (no parent) contribute no observation, exactly as PB2 drops the first,
//! `NaN`, `diff` of each trial. Only a child that occupies the population as
//! [`Pbt`](atune_core::scheduler::Pbt#pruned-members-and-small-populations)
//! defines it — running, paused, completed or pruned, never failed or waiting —
//! can contribute, so a pruned child's latest report is model data just as a
//! completed child's is. It contributes when its parent is still in the study
//! and has a report at the fork, its latest report lies after that anchor, both
//! values and the rate are finite, and its parameters map into the hypercube.
//! At an exploit, PB2 fits the [`TvGp`] to the newest [`MAX_OBSERVATIONS`] of
//! those triples and, at the **current** time `t*`, picks the `θ` maximizing
//! `μ(t*, θ) + β·σ(t*, θ)` over a seeded candidate set — the configuration with
//! the best modelled improvement *right now*, which tracks the drifting optimum.
//!
//! # Everything PBT's contract says still holds
//!
//! The exploit/explore ranking, the **scalar-only** mutation (`Cat`/`Bool` and
//! [`with_frozen`](Pb2::with_frozen) names are never perturbed, so the loop's
//! scalar-only fork guard always accepts the result), the checkpoint
//! contract, the single-seed scope and the one honestly
//! reported fork-does-not-stop-the-parent seam limitation are all inherited from
//! [`Pbt`](atune_core::scheduler::Pbt) unchanged; read that type's docs for them.
//! So are its opt-in [horizon](Pb2::with_horizon) and
//! [tie policy](Pb2::with_tie_break).
//!
//! # Determinism
//!
//! PB2 is **stateless-by-recomputation** ([`state`](atune_core::scheduler::Scheduler::state) is `None`):
//! it refits the whole [`TvGp`] from the ask-time [`StudyView`](atune_core::study::StudyView) on every
//! decision. The GP fit is a closed form (median-heuristic lengthscale, an `ε`
//! grid maximized by marginal likelihood — no optimizer, no seed), and the only
//! randomness is the exploit's parent choice and acquisition candidate set, both
//! drawn from a [`ChaCha8Rng`](rand_chacha::ChaCha8Rng) seeded from the reporting
//! trial's derived seed and the step (`seed_for(..., Stream::Scheduler)`, never
//! ambient entropy — the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! So, like every
//! history-dependent scheduler: **single-worker + fixed seed → reproducible
//! bit-for-bit**; **parallel → replayable, not pre-determined**.
//!
//! # Opt-in model fixes
//!
//! Six settings, all off by default so default seeded output is unchanged,
//! carry the in-run controller's model fixes to trial-level populations:
//! [`with_estimated_noise`](Pb2::with_estimated_noise),
//! [`with_round_time`](Pb2::with_round_time),
//! [`with_segments`](Pb2::with_segments),
//! [`with_start_fitness`](Pb2::with_start_fitness),
//! [`with_sibling_diversity`](Pb2::with_sibling_diversity) and
//! [`with_trust_region`](Pb2::with_trust_region). Each method documents what
//! it changes.
//!
//! ```
//! use atune::scheduler::Pb2;
//!
//! // Decide every 10 resource units; PBT-family defaults (bottom/top 20 %).
//! let pb2 = Pb2::try_new(10)?;
//! assert_eq!(pb2.interval(), 10);
//! # Ok::<(), atune_core::Error>(())
//! ```

mod feasibility;
pub mod gp;
pub mod inrun;
pub mod ipbt;
pub mod kernel;

pub use feasibility::Feasibility;
pub use gp::TvGp;
pub use inrun::{Exploit, Explore, InRunPopulation, InRunPopulationBuilder, LineageEntry};
pub use ipbt::{Action, Best, Ipbt, IpbtBuilder, Round};
pub use kernel::{MAX_EPSILON, TvKernel, temporal_factor};

mod scheduler;
pub use scheduler::{
    DEFAULT_BOTTOM_FRACTION, DEFAULT_CANDIDATES, DEFAULT_REFINEMENT_ROUNDS, DEFAULT_TOP_FRACTION,
    MAX_CANDIDATES, MAX_OBSERVATIONS, MIN_OBSERVATIONS, Pb2,
};

/// `theta` with the start-fitness coordinate appended, if any.
fn with_start(theta: &[f64], start: Option<f64>) -> Vec<f64> {
    let mut input = theta.to_vec();
    if let Some(start) = start {
        input.push(start);
    }
    input
}
