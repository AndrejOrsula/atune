//! PB2 — Population-Based Bandit, the first **facade** [`Scheduler`].
//!
//! PB2 (Parker-Holder et al. 2020) is a time-varying **GP-bandit** variant of
//! [`Pbt`](atune_core::scheduler::Pbt). It keeps PBT's whole population skeleton —
//! at a fixed interval an **underperformer** exploits a **top performer** (copies
//! its checkpoint via a [`Decision::Fork`]) and **explores** (perturbs the copied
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
//!   oriented so *higher is better* for either [`Direction`].
//!
//! Roots (no parent) contribute no observation, exactly as PB2 drops the first,
//! `NaN`, `diff` of each trial. At an exploit, PB2 fits the [`TvGp`] to
//! those triples and, at the **current** time `t*`, picks the `θ` maximizing
//! `μ(t*, θ) + β·σ(t*, θ)` over a seeded candidate set — the configuration with the
//! best modelled improvement *right now*, which tracks the drifting optimum.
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
//! PB2 is **stateless-by-recomputation** ([`state`](Scheduler::state) is `None`):
//! it refits the whole [`TvGp`] from the ask-time [`StudyView`] on every
//! decision. The GP fit is a closed form (median-heuristic lengthscale, an `ε`
//! grid maximized by marginal likelihood — no optimizer, no seed), and the only
//! randomness is the exploit's parent choice and acquisition candidate set, both
//! drawn from a [`ChaCha8Rng`] seeded from the reporting
//! trial's derived seed and the step (`seed_for(..., Stream::Scheduler)`, never
//! ambient entropy — the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! So, like every
//! history-dependent scheduler: **single-worker + fixed seed → reproducible
//! bit-for-bit**; **parallel → replayable, not pre-determined**.
//!
//! ```
//! use atune::scheduler::Pb2;
//!
//! // Decide every 10 resource units; PBT-family defaults (bottom/top 20 %).
//! let pb2 = Pb2::new(10)?;
//! assert_eq!(pb2.interval(), 10);
//! # Ok::<(), atune_core::Error>(())
//! ```

pub mod gp;
pub mod inrun;
pub mod kernel;

pub use gp::TvGp;
pub use inrun::{Exploit, Explore, InRunPopulation, InRunPopulationBuilder, LineageEntry};
pub use kernel::{MAX_EPSILON, TvKernel, temporal_factor};

use atune_core::error::{Error, Result};
use atune_core::id::TrialId;
use atune_core::scheduler::{
    Decision, FanReportMode, PopulationDecision, PopulationReport, PopulationReportMode, Scheduler,
    SchedulerState, TieBreak, population_view,
};
use atune_core::seed::{Stream, rng_from_seed, seed_for};
use atune_core::space::{Assignment, Distribution, ParamValue};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use std::collections::{BTreeSet, HashMap};

/// The default **exploit** quantile: the worst 20 % of the population exploit
/// (the PBT/PB2 default).
pub const DEFAULT_BOTTOM_FRACTION: f64 = 0.2;

/// The default **top** quantile: an exploit copies a random member of the best
/// 20 %.
pub const DEFAULT_TOP_FRACTION: f64 = 0.2;

/// The default number of seeded GP-UCB acquisition candidates evaluated per
/// exploit.
pub const DEFAULT_CANDIDATES: usize = 256;

/// The default number of deterministic coordinate-refinement rounds applied to
/// the best acquisition candidate.
pub const DEFAULT_REFINEMENT_ROUNDS: usize = 6;

/// The largest acquisition candidate set [`Pb2::with_candidates`] accepts.
pub const MAX_CANDIDATES: usize = 4096;

/// The smallest number of `(t, θ) → y` improvement observations before PB2 trusts
/// the GP. Below it the exploit falls back to a random perturbation (the warmup
/// regime, exactly as [`GpEi`](crate::gp::GpEi) draws from `Qmc` under its warmup
/// floor).
pub const MIN_OBSERVATIONS: usize = 3;

/// The `c₁` constant of PB2's TV-GP-UCB exploration schedule
/// `β_t = √(c₁·ln(c₂·N))` (`pb2.py` `UCB`).
const UCB_C1: f64 = 0.2;

/// The `c₂` constant of PB2's TV-GP-UCB exploration schedule.
const UCB_C2: f64 = 0.4;

/// The floor the auto-`β` schedule's radicand is clamped to, so `β` is always a
/// small positive number (never `0`/`NaN`) even for a tiny population.
const BETA_FLOOR: f64 = 0.01;

/// The unit-space half-width of the warmup / control-arm random perturbation: a
/// child axis is the parent's `θ` shifted by `±PERTURB_UNIT_STEP`, clamped to
/// `[0, 1]`.
const PERTURB_UNIT_STEP: f64 = 0.1;

/// The initial half-width of the acquisition coordinate-refinement search, in unit
/// coordinates; halved each round (mirrors [`GpEi`](crate::gp::GpEi)).
const INITIAL_REFINE_STEP: f64 = 0.2;

/// The FIRE-PBT smoothed-fitness margin: with the variance-aware exploit on, an
/// underperformer whose disadvantage is within `FIRE_MARGIN · σ_fitness` of the
/// field is **not** exploited (its deficit is within the noise).
const FIRE_MARGIN: f64 = 1.0;

/// A resource step as an `f64` (a step is tiny, exact in `f64`).
#[expect(
    clippy::cast_precision_loss,
    reason = "a resource step / population count is tiny and exact in f64"
)]
fn step_as_f64(step: u64) -> f64 {
    step as f64
}

/// A count as an `f64` without a lossy cast (bounded by the population).
fn count_as_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// A value oriented so **higher is better** for either direction — the frame the
/// improvement `y` and the acquisition are computed in.
fn oriented(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Maximize => value,
        Direction::Minimize => -value,
    }
}

/// The last `(step, value)` a trial reported for objective `obj`, if any.
fn last_report(trial: &FrozenTrial, obj: usize) -> Option<(u64, f64)> {
    trial
        .intermediates
        .last()
        .and_then(|(step, values)| values.get(obj).map(|v| (*step, *v)))
}

/// A trial's objective value at an exact resource level `step` — the facade
/// re-implementation of `atune_core`'s private `value_at_step`, reading the `pub`
/// [`FrozenTrial::intermediates`] directly (matched by exact `step` equality).
fn value_at_step(trial: &FrozenTrial, step: u64, obj: usize) -> Option<f64> {
    trial
        .intermediates
        .iter()
        .find(|(reported, _)| *reported == step)
        .and_then(|(_, values)| values.get(obj).copied())
}

/// Whether a trial's life-cycle state lets it occupy the population at an interval
/// (mirrors [`Pbt`](atune_core::scheduler::Pbt)).
const fn occupies_population(state: TrialState) -> bool {
    matches!(
        state,
        TrialState::Complete | TrialState::Pruned | TrialState::Running | TrialState::Paused
    )
}

/// `floor(fraction · n)` for a quantile over a population of `n`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a population count is tiny (exact in f64); the product lies in [0, n], so the floored cast is non-negative and within usize"
)]
fn quantile_count(fraction: f64, n: usize) -> usize {
    (fraction.clamp(0.0, 1.0) * n as f64).floor() as usize
}

/// One `(t, θ) → y` improvement observation read from the population's lineages.
#[derive(Debug, Clone)]
struct Observation {
    /// The (raw, un-normalized) training time — the child's report step.
    time: f64,
    /// The child's scalar hyperparameters in unit space.
    theta: Vec<f64>,
    /// The oriented per-unit-time improvement the child earned over its parent.
    y: f64,
}

/// PB2: population-based training with a **time-varying GP-UCB** explore
/// step.
///
/// The exploit/explore skeleton, the interval gate, the quantiles, the frozen-set
/// scalar-shape trap and the checkpoint contract are all [`Pbt`](atune_core::scheduler::Pbt)'s;
/// the one difference is that the explore step's new hyperparameters are chosen by
/// maximizing a GP-UCB acquisition over a bespoke [`TvGp`], not by a
/// random multiplicative perturbation. See the [module documentation](self).
#[derive(Debug, Clone, PartialEq)]
pub struct Pb2 {
    /// The interval, in the study's [`ResourceUnit`](atune_core::study::ResourceUnit),
    /// at which the population is ranked.
    interval: u64,
    /// The fraction of the population that exploits (the worst `bottom_fraction`).
    bottom_fraction: f64,
    /// The fraction of the population an exploit may copy (the best `top_fraction`).
    top_fraction: f64,
    /// Parameter names the explore step must never perturb (the scalar-shape trap;
    /// see [`Pbt::with_frozen`](atune_core::scheduler::Pbt::with_frozen)).
    frozen: BTreeSet<String>,
    /// Which objective dimension to rank and model by.
    obj: usize,
    /// The UCB exploration weight `β`, or `None` for PB2's `√(c₁·ln(c₂·N))`
    /// schedule.
    beta: Option<f64>,
    /// The number of seeded acquisition candidates evaluated per exploit.
    candidates: usize,
    /// The number of deterministic coordinate-refinement rounds.
    refinement_rounds: usize,
    /// Whether the exploit uses the GP-UCB choice (`true`) or the random
    /// perturbation the warmup uses (`false`) — the ablation's control arm.
    gp_exploit: bool,
    /// Whether the FIRE-PBT variance-aware exploit is on (off = faithful PB2).
    variance_aware: bool,
    /// The trials' final report step, if declared: a report at or past it is
    /// terminal and never forks.
    horizon: Option<u64>,
    /// How a reporter ranks against members with exactly its value.
    ties: TieBreak,
}

impl Pb2 {
    /// Builds a PB2 scheduler that decides every `interval` resource units, with
    /// the PBT-family defaults ([`DEFAULT_BOTTOM_FRACTION`],
    /// [`DEFAULT_TOP_FRACTION`]) and the GP-UCB explore step.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `interval` is
    /// `0` — an interval of zero would gate every trial before it has run.
    pub fn new(interval: u64) -> Result<Self> {
        if interval == 0 {
            return Err(Error::InvalidSpace(
                "a PB2 interval must be >= 1: an interval of 0 would rank every trial before it \
                 has trained"
                    .into(),
            ));
        }
        Ok(Self {
            interval,
            bottom_fraction: DEFAULT_BOTTOM_FRACTION,
            top_fraction: DEFAULT_TOP_FRACTION,
            frozen: BTreeSet::new(),
            obj: 0,
            beta: None,
            candidates: DEFAULT_CANDIDATES,
            refinement_rounds: DEFAULT_REFINEMENT_ROUNDS,
            gp_exploit: true,
            variance_aware: false,
            horizon: None,
            ties: TieBreak::Strict,
        })
    }

    /// Sets the **exploit** quantile — the worst `fraction` exploit (finite
    /// values clamped to `[0, 1]`; `0` disables exploiting). A non-finite value
    /// is retained and rejected when a report uses the scheduler.
    #[must_use]
    pub fn with_bottom_fraction(mut self, fraction: f64) -> Self {
        self.bottom_fraction = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            fraction
        };
        self
    }

    /// Sets the **top** quantile — an exploit copies a random member of the best
    /// `fraction` (finite values clamped to `[0, 1]`; `0` disables exploiting).
    /// A non-finite value is retained and rejected when a report uses the
    /// scheduler.
    #[must_use]
    pub fn with_top_fraction(mut self, fraction: f64) -> Self {
        self.top_fraction = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            fraction
        };
        self
    }

    /// Names parameters the explore step must **never** perturb (the scalar-shape
    /// trap; see [`Pbt::with_frozen`](atune_core::scheduler::Pbt::with_frozen)).
    /// Calling it twice **adds** to the set.
    #[must_use]
    pub fn with_frozen<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.frozen.extend(names.into_iter().map(Into::into));
        self
    }

    /// The parameter names the explore step never perturbs, in sorted order.
    pub fn frozen(&self) -> impl Iterator<Item = &str> {
        self.frozen.iter().map(String::as_str)
    }

    /// Selects which objective dimension PB2 ranks and models by (default `0`).
    #[must_use]
    pub const fn with_objective(mut self, obj: usize) -> Self {
        self.obj = obj;
        self
    }

    /// Sets a **fixed** UCB exploration weight `β`; the default (unset) uses PB2's
    /// `β_t = √(c₁·ln(c₂·N))` schedule (larger `β` explores more). The raw
    /// value is retained by this infallible builder; it must be finite and
    /// non-negative when a report uses the scheduler.
    #[must_use]
    pub const fn with_beta(mut self, beta: f64) -> Self {
        self.beta = Some(beta);
        self
    }

    /// Sets the number of seeded acquisition candidates, clamped to
    /// `1..=`[`MAX_CANDIDATES`].
    #[must_use]
    pub const fn with_candidates(mut self, candidates: usize) -> Self {
        self.candidates = if candidates < 1 {
            1
        } else if candidates > MAX_CANDIDATES {
            MAX_CANDIDATES
        } else {
            candidates
        };
        self
    }

    /// Sets the number of deterministic coordinate-refinement rounds.
    #[must_use]
    pub const fn with_refinement_rounds(mut self, rounds: usize) -> Self {
        self.refinement_rounds = rounds;
        self
    }

    /// Turns the **GP-UCB** explore step off (`false`): every exploit then uses the
    /// random multiplicative perturbation PB2's warmup uses.
    ///
    /// This is the ablation's **control arm** — it isolates the GP-bandit's
    /// contribution: PB2 with the GP off is PBT's population machinery driven by a
    /// blind perturbation, so a win that survives here would not be the GP's doing.
    /// Default `true` (the GP-UCB explore step).
    #[must_use]
    pub const fn with_gp_exploit(mut self, gp_exploit: bool) -> Self {
        self.gp_exploit = gp_exploit;
        self
    }

    /// Turns on the **FIRE-PBT variance-aware exploit** (default off).
    ///
    /// FIRE-PBT (Dalibard & Jaderberg 2021) critiques PBT/PB2's *greedy* exploit:
    /// copying the single best member is only sound when its advantage exceeds its
    /// **fitness uncertainty** — otherwise the population collapses onto a member
    /// that is merely lucky. With this on, an underperformer whose disadvantage is
    /// within `FIRE_MARGIN·σ_fitness` of the field is left to
    /// [`Continue`](Decision::Continue) rather than forced to exploit noise. Kept
    /// minimal and **off by default**, so the default is faithful PB2.
    #[must_use]
    pub const fn with_variance_aware(mut self, variance_aware: bool) -> Self {
        self.variance_aware = variance_aware;
        self
    }

    /// Declares `final_step`, the resource step at which every trial ends.
    ///
    /// A report at or past it is **terminal**: it is recorded and ranked
    /// against, but never forks, exactly as
    /// [`Pbt::with_horizon`](atune_core::scheduler::Pbt::with_horizon). A
    /// `final_step` of `0` is rejected when a report uses the scheduler.
    #[must_use]
    pub const fn with_horizon(mut self, final_step: u64) -> Self {
        self.horizon = Some(final_step);
        self
    }

    /// Sets how a reporter ranks against members tied with its value (default
    /// [`TieBreak::Strict`]; see
    /// [`Pbt::with_tie_break`](atune_core::scheduler::Pbt::with_tie_break)).
    /// The seeded draw uses its own stream, so the parent choice and the
    /// acquisition candidates are unchanged.
    #[must_use]
    pub const fn with_tie_break(mut self, ties: TieBreak) -> Self {
        self.ties = ties;
        self
    }

    /// The declared final report step, if any (see
    /// [`with_horizon`](Pb2::with_horizon)).
    #[must_use]
    pub const fn horizon(&self) -> Option<u64> {
        self.horizon
    }

    /// The tie policy (see [`with_tie_break`](Pb2::with_tie_break)).
    #[must_use]
    pub const fn tie_break(&self) -> TieBreak {
        self.ties
    }

    /// The interval, in the study's resource unit, at which PB2 decides.
    #[must_use]
    pub const fn interval(&self) -> u64 {
        self.interval
    }

    /// The exploit quantile.
    #[must_use]
    pub const fn bottom_fraction(&self) -> f64 {
        self.bottom_fraction
    }

    /// The top quantile.
    #[must_use]
    pub const fn top_fraction(&self) -> f64 {
        self.top_fraction
    }

    /// The configured number of acquisition candidates.
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }

    /// `true` if the GP-UCB explore step is on (the default).
    #[must_use]
    pub const fn gp_exploit(&self) -> bool {
        self.gp_exploit
    }

    /// `true` if the FIRE-PBT variance-aware exploit is on.
    #[must_use]
    pub const fn variance_aware(&self) -> bool {
        self.variance_aware
    }

    /// Checks configuration at the fallible scheduler boundary.
    ///
    /// Finite fractions preserve the existing clamping behavior; non-finite
    /// values are retained by the infallible builders and rejected before any
    /// population or GP work. Candidate count retains the established
    /// `1..=`[`MAX_CANDIDATES`] bound; refinement rounds are an intentional
    /// caller-selected work count and are not capped here.
    fn validate(&self) -> Result<()> {
        if self.interval == 0 {
            return Err(Error::InvalidSpace(
                "a PB2 interval must be at least 1".into(),
            ));
        }
        if self.horizon == Some(0) {
            return Err(Error::InvalidSpace(
                "a PB2 horizon must be at least 1: step 0 is the start line, not a final report"
                    .into(),
            ));
        }
        if !self.bottom_fraction.is_finite() || !(0.0..=1.0).contains(&self.bottom_fraction) {
            return Err(Error::InvalidSpace(format!(
                "PB2 bottom fraction must be finite and in [0, 1], got {}",
                self.bottom_fraction
            )));
        }
        if !self.top_fraction.is_finite() || !(0.0..=1.0).contains(&self.top_fraction) {
            return Err(Error::InvalidSpace(format!(
                "PB2 top fraction must be finite and in [0, 1], got {}",
                self.top_fraction
            )));
        }
        if let Some(beta) = self.beta
            && (!beta.is_finite() || beta < 0.0)
        {
            return Err(Error::InvalidSpace(format!(
                "PB2 beta must be finite and non-negative, got {beta}"
            )));
        }
        if self.candidates == 0 || self.candidates > MAX_CANDIDATES {
            return Err(Error::InvalidSpace(format!(
                "PB2 candidate count must be in 1..={MAX_CANDIDATES}, got {}",
                self.candidates
            )));
        }
        Ok(())
    }

    /// The exploit-and-explore decision for `value` reported at `step` by
    /// `reporter`. Split out of [`on_report`](Scheduler::on_report) so it is
    /// testable without the loop.
    fn decide(&self, view: &StudyView, reporter: &TrialMeta, step: u64, value: f64) -> Decision {
        let [direction] = view.directions() else {
            return Decision::Continue;
        };
        let direction = *direction;

        if step == 0 || !step.is_multiple_of(self.interval) {
            return Decision::Continue;
        }
        // A terminal report is recorded and ranked against; it never forks.
        if self.horizon.is_some_and(|horizon| step >= horizon) {
            return Decision::Continue;
        }

        // The population that reached this interval (mirrors `Pbt::decide`).
        let members: Vec<(&FrozenTrial, f64)> = view
            .all()
            .filter(|trial| trial.id != reporter.id && occupies_population(trial.state))
            .filter_map(|trial| value_at_step(trial, step, self.obj).map(|v| (trial, v)))
            .collect();

        let n = members.len() + 1; // + the reporter
        let n_bottom = quantile_count(self.bottom_fraction, n);
        let n_top = quantile_count(self.top_fraction, n);
        if n_bottom == 0 || n_top == 0 {
            return Decision::Continue;
        }

        let strictly_better = members
            .iter()
            .filter(|(_, other)| direction.is_better(*other, value))
            .count();
        // Every non-strict policy places the reporter uniformly inside its tie
        // group (mirrors `Pbt::decide`).
        let tied_above = if self.ties == TieBreak::Strict {
            0
        } else {
            let tied = members
                .iter()
                .filter(|(_, other)| {
                    !other.is_nan()
                        && !direction.is_better(*other, value)
                        && !direction.is_better(value, *other)
                })
                .count();
            if tied == 0 {
                0
            } else {
                let decision_seed = seed_for(reporter.sampler_seed, step, Stream::Scheduler);
                let mut draw = rng_from_seed(seed_for(decision_seed, 1, Stream::Scheduler));
                draw.random_range(0..=tied)
            }
        };
        let is_underperformer = value.is_nan() || strictly_better + tied_above >= n - n_bottom;
        if !is_underperformer {
            return Decision::Continue;
        }

        // FIRE-PBT: don't exploit a deficit that is within the fitness noise.
        if self.variance_aware
            && !value.is_nan()
            && within_fitness_noise(&members, value, direction)
        {
            return Decision::Continue;
        }

        // The top set (best `n_top` finite members), mirroring `Pbt::decide`.
        let top: Vec<&FrozenTrial> = members
            .iter()
            .filter(|(_, v)| !v.is_nan())
            .filter(|(_, v)| {
                members
                    .iter()
                    .filter(|(_, other)| direction.is_better(*other, *v))
                    .count()
                    < n_top
            })
            .map(|(trial, _)| *trial)
            .collect();
        if top.is_empty() {
            return Decision::Continue;
        }

        // One seeded stream for the whole decision (parent choice then the
        // acquisition candidate draw) — reproducible, never ambient entropy.
        let mut rng = rng_from_seed(seed_for(reporter.sampler_seed, step, Stream::Scheduler));
        let parent = top[rng.random_range(0..top.len())];

        let mutation = self.explore(view, parent, step, direction, &mut rng);
        Decision::Fork {
            parent: parent.id,
            mutation,
        }
    }

    /// The explore step: the fork **mutation** — the child's chosen scalar
    /// hyperparameters, minus `Cat`/`Bool`/frozen. GP-UCB when enabled and warm,
    /// else a random perturbation of the parent.
    fn explore(
        &self,
        view: &StudyView,
        parent: &FrozenTrial,
        step: u64,
        direction: Direction,
        rng: &mut ChaCha8Rng,
    ) -> Assignment {
        let axes = tunable_axes(parent, &self.frozen);
        if axes.is_empty() {
            // Nothing to perturb (all frozen/categorical): a pure exploit — the
            // child copies the parent verbatim, an empty (always-accepted)
            // mutation.
            return Assignment::new();
        }

        let theta = if self.gp_exploit {
            self.gp_choose_theta(view, parent, step, direction, &axes, rng)
        } else {
            None
        };
        let theta = theta.unwrap_or_else(|| random_perturb_theta(parent, &axes, rng));

        assemble_mutation(&axes, &theta)
    }

    /// The GP-UCB `θ` choice, or `None` to fall back (too few observations, no
    /// usable data, or a non-factorable covariance).
    fn gp_choose_theta(
        &self,
        view: &StudyView,
        parent: &FrozenTrial,
        step: u64,
        direction: Direction,
        axes: &[(String, Distribution)],
        rng: &mut ChaCha8Rng,
    ) -> Option<Vec<f64>> {
        let observations = collect_observations(view, axes, self.obj, direction);
        if observations.len() < MIN_OBSERVATIONS {
            return None;
        }

        // Normalize the time axis to the observed span (the reference's
        // `normalize`), so `ε` acts on a comparable scale; the query time may lie
        // beyond `1` if it is past the observed horizon.
        let (t_min, t_max) = observations
            .iter()
            .map(|o| o.time)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| {
                (lo.min(t), hi.max(t))
            });
        let span = t_max - t_min;
        let normalize = |t: f64| if span > 0.0 { (t - t_min) / span } else { 0.0 };

        let times: Vec<f64> = observations.iter().map(|o| normalize(o.time)).collect();
        let thetas: Vec<Vec<f64>> = observations.iter().map(|o| o.theta.clone()).collect();
        let targets: Vec<f64> = observations.iter().map(|o| o.y).collect();

        let mean_model = TvGp::fit(&times, &thetas, &targets).ok()?;

        // Pending points: the θ of members still RUNNING at ask time, added to the
        // variance model (the reference's `m1`) so σ shrinks near a config another
        // worker is already exploring and this exploit is steered away from it. It
        // repels duplicates ACROSS concurrent workers, not same-boundary siblings:
        // PB2 is stateless-by-recomputation and sees only the ask-time `StudyView`,
        // in which this boundary's other exploits are still queued fork *templates*,
        // not Running trials. So it is inert single-worker — the reference gets
        // within-timestep diversity from a stateful `self.current` accumulator,
        // which the recompute-each-decision design deliberately forgoes.
        let query_time = normalize(step_as_f64(step));
        let pending = pending_thetas(view, parent, axes, self.obj);
        // `None` (empty pending, or a non-factorable padded covariance) means
        // "use the pending-free variance", i.e. the mean model itself.
        let padded = mean_model.with_pending(query_time, &pending);
        let variance_model = padded.as_ref().unwrap_or(&mean_model);

        let beta = self.beta.unwrap_or_else(|| auto_beta(observations.len()));
        let dim = axes.len();
        let parent_theta = theta_of(parent, axes);

        Some(self.maximize_ucb(
            &mean_model,
            variance_model,
            query_time,
            dim,
            beta,
            parent_theta,
            rng,
        ))
    }

    /// Maximizes `μ(t*, θ) + β·σ(t*, θ)` over `[0, 1]^d`: the parent's `θ` as the
    /// incumbent, a seeded random candidate set, then deterministic coordinate
    /// refinement (mirrors [`GpEi`](crate::gp::GpEi)'s acquisition search).
    #[expect(
        clippy::too_many_arguments,
        reason = "the acquisition maximizer legitimately needs both GP models (mean and pending-aware variance), the query time, the dimension, the exploration weight, the incumbent θ and the seeded rng"
    )]
    fn maximize_ucb(
        &self,
        mean_model: &TvGp,
        variance_model: &TvGp,
        query_time: f64,
        dim: usize,
        beta: f64,
        parent_theta: Option<Vec<f64>>,
        rng: &mut ChaCha8Rng,
    ) -> Vec<f64> {
        let ucb = |theta: &[f64]| mean_model.ucb(variance_model, query_time, theta, beta);

        let mut best_x = parent_theta.unwrap_or_else(|| vec![0.5; dim]);
        let mut best_acq = ucb(&best_x);

        for _ in 0..self.candidates {
            let candidate: Vec<f64> = (0..dim).map(|_| rng.random::<f64>()).collect();
            let acq = ucb(&candidate);
            if acq > best_acq {
                best_acq = acq;
                best_x = candidate;
            }
        }

        let mut refine_step = INITIAL_REFINE_STEP;
        for _ in 0..self.refinement_rounds {
            for axis in 0..dim {
                for &delta in &[refine_step, -refine_step] {
                    let mut candidate = best_x.clone();
                    if let Some(slot) = candidate.get_mut(axis) {
                        *slot = (*slot + delta).clamp(0.0, 1.0);
                    }
                    let acq = ucb(&candidate);
                    if acq > best_acq {
                        best_acq = acq;
                        best_x = candidate;
                    }
                }
            }
            refine_step *= 0.5;
        }
        best_x
    }
}

impl Scheduler for Pb2 {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn population_report_mode(&self) -> PopulationReportMode {
        PopulationReportMode::Batched
    }

    fn on_population_report(
        &self,
        study: &StudyView,
        reports: &[PopulationReport],
    ) -> Result<Vec<PopulationDecision>> {
        let view = population_view(study, reports)?;
        reports
            .iter()
            .map(|report| {
                self.on_report(&view, &report.trial, report.step, &report.values)
                    .map(|decision| PopulationDecision {
                        trial: report.trial.id,
                        decision,
                    })
            })
            .collect()
    }

    /// Exploits-and-explores at each interval with the GP-UCB explore step; see the
    /// [type docs](Pb2).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a
    /// configuration knob is invalid or the selected objective is not present
    /// in the study.
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        self.validate()?;
        if self.obj >= study.directions().len() {
            return Err(Error::InvalidSpace(format!(
                "PB2 objective index {} is outside the study's {} objective(s)",
                self.obj,
                study.directions().len()
            )));
        }
        let Some(&value) = values.get(self.obj) else {
            return Ok(Decision::Continue);
        };
        Ok(self.decide(study, trial, step, value))
    }

    /// `None`: PB2's genealogy lives in storage (parent links + checkpoints), so
    /// the scheduler refits the [`TvGp`] from the [`StudyView`] each
    /// decision and persists nothing — see [the type docs](Pb2#determinism).
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }
}

/// `true` if the reporter's deficit relative to the field's **central tendency**
/// is within the field's fitness standard deviation — the FIRE-PBT
/// smoothed-fitness guard.
///
/// The mean and standard deviation are taken over the **members only** (the
/// reporter is excluded, so its own value cannot inflate or deflate the noise
/// estimate), and the deficit is `oriented(mean) − oriented(value)`. Comparing to
/// the field's *mean* rather than its single best is deliberate: a lone lucky
/// outlier must not make every other member look reliably worse (which comparing
/// to the best would). A negative deficit (a reporter at or above the mean) is
/// trivially within the noise. Fewer than two finite members is never "within
/// noise" (there is nothing to estimate).
fn within_fitness_noise(members: &[(&FrozenTrial, f64)], value: f64, direction: Direction) -> bool {
    let values: Vec<f64> = members
        .iter()
        .map(|(_, v)| *v)
        .filter(|v| v.is_finite())
        .collect();
    let n = values.len();
    if n < 2 {
        return false;
    }
    let mean = values.iter().sum::<f64>() / count_as_f64(n);
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count_as_f64(n);
    let std = var.sqrt();
    oriented(mean, direction) - oriented(value, direction) <= FIRE_MARGIN * std
}

/// PB2's TV-GP-UCB exploration weight `β_t = √(max(floor, c₁·ln(c₂·N)))` for a
/// population of `n` observations (`pb2.py` `UCB`), floored so it is always a
/// small positive number.
fn auto_beta(n: usize) -> f64 {
    let radicand = UCB_C1 * (UCB_C2 * count_as_f64(n)).ln();
    radicand.max(BETA_FLOOR).sqrt()
}

/// The **scalar, non-frozen** parameters of `parent` that carry a known
/// [`Distribution`] — the axes the explore step tunes — as `(name, distribution)`
/// pairs, sorted by name (the [`Assignment`] iterates sorted).
fn tunable_axes(parent: &FrozenTrial, frozen: &BTreeSet<String>) -> Vec<(String, Distribution)> {
    let mut axes = Vec::new();
    for (name, value) in &parent.params {
        if frozen.contains(name) {
            continue;
        }
        if !matches!(value, ParamValue::F64(_) | ParamValue::I64(_)) {
            continue;
        }
        if let Some(dist) = parent.distributions.get(name) {
            axes.push((name.clone(), dist.clone()));
        }
    }
    axes
}

/// A trial's `θ` in unit space over `axes`, using the axes' distributions; `None`
/// if any axis is missing or its value cannot be encoded.
fn theta_of(trial: &FrozenTrial, axes: &[(String, Distribution)]) -> Option<Vec<f64>> {
    let mut theta = Vec::with_capacity(axes.len());
    for (name, dist) in axes {
        let value = trial.params.get(name)?;
        theta.push(dist.to_unit(value).ok()?);
    }
    Some(theta)
}

/// Reads the population's `(t, θ) → y` improvement observations along every
/// lineage: for a trial `c` with parent `p` (both occupants with a value), the
/// oriented per-unit-time improvement over its parent, at `c`'s report time, with
/// `c`'s `θ`. Roots contribute nothing (PB2 drops the first `NaN` diff).
fn collect_observations(
    view: &StudyView,
    axes: &[(String, Distribution)],
    obj: usize,
    direction: Direction,
) -> Vec<Observation> {
    let by_id: HashMap<TrialId, &FrozenTrial> = view.all().map(|t| (t.id, t)).collect();
    let mut observations = Vec::new();
    for child in view.all() {
        if !occupies_population(child.state) {
            continue;
        }
        let Some(parent_id) = child.parent else {
            continue;
        };
        let Some(parent) = by_id.get(&parent_id) else {
            continue;
        };
        let (Some((t_c, v_c)), Some((t_p, v_p))) =
            (last_report(child, obj), last_report(parent, obj))
        else {
            continue;
        };
        // Steps are finite integers, so `dt` is never NaN; a non-positive `dt`
        // (a root or an out-of-order pair) contributes no improvement row.
        let dt = step_as_f64(t_c) - step_as_f64(t_p);
        if dt <= 0.0 || !v_c.is_finite() || !v_p.is_finite() {
            continue;
        }
        let Some(theta) = theta_of(child, axes) else {
            continue;
        };
        let y = (oriented(v_c, direction) - oriented(v_p, direction)) / dt;
        if !y.is_finite() {
            continue;
        }
        observations.push(Observation {
            time: step_as_f64(t_c),
            theta,
            y,
        });
    }
    observations
}

/// The `θ` of the in-flight (`Running`) population members other than `parent` and
/// the reporter's own lineage — the pending suggestions the variance model repels
/// from. Empty under a single worker (no concurrent running members).
fn pending_thetas(
    view: &StudyView,
    parent: &FrozenTrial,
    axes: &[(String, Distribution)],
    obj: usize,
) -> Vec<Vec<f64>> {
    view.all()
        .filter(|t| t.id != parent.id && t.state == TrialState::Running)
        // Only trials that have not yet produced a usable improvement row (a
        // genuine in-flight suggestion, not already-modelled data).
        .filter(|t| last_report(t, obj).is_none() || t.parent.is_none())
        .filter_map(|t| theta_of(t, axes))
        .collect()
}

/// A random unit-space perturbation of the parent's `θ`: each axis shifted by
/// `±PERTURB_UNIT_STEP` (a seeded coin per axis), clamped to `[0, 1]`. PB2's warmup
/// / GP-off explore step — a blind local move, PBT's random perturbation in unit
/// space.
fn random_perturb_theta(
    parent: &FrozenTrial,
    axes: &[(String, Distribution)],
    rng: &mut ChaCha8Rng,
) -> Vec<f64> {
    let base = theta_of(parent, axes).unwrap_or_else(|| vec![0.5; axes.len()]);
    base.into_iter()
        .map(|u| {
            let delta = if rng.random::<bool>() {
                PERTURB_UNIT_STEP
            } else {
                -PERTURB_UNIT_STEP
            };
            (u + delta).clamp(0.0, 1.0)
        })
        .collect()
}

/// Snaps a unit-space `θ` back into a fork [`mutation`](Decision::Fork) over the
/// tunable `axes` — each axis a scalar (`F64`/`I64`) the fork guard accepts.
fn assemble_mutation(axes: &[(String, Distribution)], theta: &[f64]) -> Assignment {
    let mut mutation = Assignment::new();
    for ((name, dist), &coord) in axes.iter().zip(theta.iter()) {
        if let Ok(value) = dist.from_unit(coord) {
            mutation.insert(name.clone(), value);
        }
    }
    mutation
}

#[cfg(test)]
mod tests;
