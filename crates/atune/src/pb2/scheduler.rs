use super::TvGp;
use crate::gp::linalg;
use crate::{gp, sampler_utils};
use atune_core::error::{Error, Result};
use atune_core::id::TrialId;
use atune_core::scheduler::{
    Decision, FanReportMode, PopulationDecision, PopulationReport, PopulationReportMode,
    RestartMode, Scheduler, SchedulerState, TieBreak, shared,
};
use atune_core::seed::Stream;
use atune_core::space::{Assignment, Distribution, ParamValue};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState};
use atune_core::{scheduler as core_scheduler, seed};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
#[cfg(test)]
use std::cell::Cell;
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
/// the GP.
///
/// Below it the exploit falls back to a random perturbation (the warmup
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
pub(super) const PERTURB_UNIT_STEP: f64 = 0.1;

/// The initial half-width of the acquisition coordinate-refinement search, in unit
/// coordinates; halved each round (mirrors [`GpEi`](crate::gp::GpEi)).
pub(super) const INITIAL_REFINE_STEP: f64 = 0.2;

/// The FIRE-PBT smoothed-fitness margin: with the variance-aware exploit on, an
/// underperformer whose disadvantage is within `FIRE_MARGIN · σ_fitness` of the
/// field is **not** exploited (its deficit is within the noise).
const FIRE_MARGIN: f64 = 1.0;

/// The most improvement rows a decision fits the GP to, on the default
/// lineage path and on [`Pb2::with_segments`]'s alike.
///
/// The fit is cubic in the rows, so without a cap every decision of a long
/// study would cost more than the last. The rows kept are the newest: those
/// with the latest report steps, and among rows at one step those of the
/// higher trial numbers. The window is [`gp::MAX_TRAIN`](crate::gp::MAX_TRAIN),
/// the one [`GpEi`](crate::gp::GpEi) and CARBS fit their completed trials to.
pub const MAX_OBSERVATIONS: usize = gp::MAX_TRAIN;

/// How many ranked candidates [`Pb2::with_sibling_diversity`] tries before it
/// accepts a duplicate configuration.
const DUPLICATE_RETRIES: usize = 16;

/// A resource step as an `f64` (a step is tiny, exact in `f64`).
#[expect(
    clippy::cast_precision_loss,
    reason = "a resource step / population count is tiny and exact in f64"
)]
fn step_as_f64(step: u64) -> f64 {
    step as f64
}

/// A value oriented so **higher is better** for either direction — the frame the
/// improvement `y` and the acquisition are computed in.
pub(super) fn oriented(value: f64, direction: Direction) -> f64 {
    sampler_utils::orient(value, direction)
}

/// The last `(step, value)` a trial reported for objective `obj`, if any.
fn last_report(trial: &FrozenTrial, obj: usize) -> Option<(u64, f64)> {
    let Intermediate { step, values } = trial.intermediates.last()?;
    values.get(obj).map(|v| (*step, *v))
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
    /// The oriented fitness the improvement started from (read only by
    /// [`Pb2::with_start_fitness`]).
    start: f64,
}

#[cfg(test)]
thread_local! {
    /// The [`TvGp`] fits this thread's PB2 decisions made, read by the
    /// regression test.
    static FITS: Cell<usize> = const { Cell::new(0) };
}

/// A configuration already present at this boundary, or proposed earlier in
/// the same batch ([`Pb2::with_sibling_diversity`]).
#[derive(Debug, Clone)]
struct Taken {
    /// Unit-space coordinates over the tuned axes.
    theta: Vec<f64>,
    /// The scalar values over the tuned axes, as a fork mutation would carry.
    params: Assignment,
    /// The oriented fitness the configuration starts its next interval from.
    start: Option<f64>,
}

struct DecisionContext<'a> {
    direction: Direction,
    members: Vec<(&'a FrozenTrial, f64)>,
    n_bottom: usize,
    n_top: usize,
}

struct ExplorationState<'a> {
    view: &'a StudyView,
    parent: &'a FrozenTrial,
    step: u64,
    direction: Direction,
    axes: Vec<(String, Distribution)>,
    parent_theta: Vec<f64>,
    bounds: Vec<(f64, f64)>,
    donor_start: Option<f64>,
    taken: Vec<Taken>,
    had_earlier: bool,
}

/// One population batch's scratch state: the proposals made so far and
/// the GP fits they used.
#[derive(Debug, Default)]
struct Batch {
    /// The proposals made earlier in the batch.
    earlier: Vec<Taken>,
    /// The fits made earlier in the batch.
    fits: BatchFits,
}

/// The latest [`TvGp`] fit of one population batch.
///
/// Every decision of a batch reads the same view, so its underperformers
/// usually fit the GP to the same observations. A fit is reused only when its
/// constructor and inputs match bit for bit; the fit is deterministic, so a
/// reused fit is exactly the one a refit would produce. Only the latest fit is
/// kept: inputs that differ per decision, such as a donor's start fitness,
/// refit as before and hold one fit at a time.
#[derive(Debug, Default)]
struct BatchFits {
    latest: Option<(FitKey, Option<TvGp>)>,
}

/// What one [`TvGp`] fit depends on: its constructor and its exact inputs.
#[derive(Debug, PartialEq, Eq)]
struct FitKey {
    noisy: bool,
    times: Vec<u64>,
    inputs: Vec<Vec<u64>>,
    targets: Vec<u64>,
}

impl BatchFits {
    /// The GP over `inputs` at `times` fitted to `targets`, by
    /// [`TvGp::try_new_with_noise`] when `noisy`, else [`TvGp::try_new`],
    /// reused when the latest fit had the same inputs; `None` when it cannot
    /// be fitted.
    fn fit(
        &mut self,
        noisy: bool,
        times: &[f64],
        inputs: &[Vec<f64>],
        targets: &[f64],
    ) -> Option<&TvGp> {
        let key = FitKey {
            noisy,
            times: bits(times),
            inputs: inputs.iter().map(Vec::as_slice).map(bits).collect(),
            targets: bits(targets),
        };
        if self.latest.as_ref().is_none_or(|(seen, _)| *seen != key) {
            #[cfg(test)]
            FITS.with(|fits| fits.set(fits.get() + 1));
            let gp = if noisy {
                TvGp::try_new_with_noise(times, inputs, targets)
            } else {
                TvGp::try_new(times, inputs, targets)
            };
            self.latest = Some((key, gp.ok()));
        }
        self.latest.as_ref().and_then(|(_, gp)| gp.as_ref())
    }
}

/// The exact bit patterns of `values`, so equal keys mean identical inputs.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().copied().map(f64::to_bits).collect()
}

/// PB2: population-based training with a **time-varying GP-UCB** explore
/// step.
///
/// The exploit/explore skeleton, the interval gate, the quantiles, the frozen-set
/// scalar-shape trap and the checkpoint contract are all [`Pbt`](atune_core::scheduler::Pbt)'s;
/// the one difference is that the explore step's new hyperparameters are chosen by
/// maximizing a GP-UCB acquisition over a bespoke [`TvGp`], not by a
/// random multiplicative perturbation. See the [PB2 module documentation](crate::pb2).
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool is an independent opt-in switch of a published builder, not a state machine"
)]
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
    /// The restart an exploit emits instead of a fork, if configured.
    restart: Option<RestartMode>,
    /// Fit the GP's observation noise (off = fixed `1e-6`).
    estimated_noise: bool,
    /// GP time in decision intervals (off = span-normalized steps).
    round_time: bool,
    /// Per-interval segment observations, roots included.
    segments: bool,
    /// Start fitness as a GP input (needs `segments`).
    start_fitness: bool,
    /// Pending boundary configurations and duplicate rejection.
    sibling_diversity: bool,
    /// The unit-space half-width proposals stay within around the parent.
    trust_region: Option<f64>,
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
    pub fn try_new(interval: u64) -> Result<Self> {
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
            restart: None,
            estimated_noise: false,
            round_time: false,
            segments: false,
            start_fitness: false,
            sibling_diversity: false,
            trust_region: None,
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
    /// <code>1..=[MAX_CANDIDATES]</code>.
    #[must_use]
    pub const fn with_candidates(mut self, candidates: usize) -> Self {
        self.candidates = sampler_utils::clamp_candidate_count(candidates, MAX_CANDIDATES);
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

    /// Makes every exploit a [`Restart`](Decision::Restart) in `mode` instead
    /// of a [`Fork`](Decision::Fork) (default: fork; see
    /// [`Pbt::with_restart`](atune_core::scheduler::Pbt::with_restart)). The
    /// donor and the GP-UCB mutation are chosen exactly as for a fork. An
    /// invalid mode is rejected when a report uses the scheduler.
    #[must_use]
    pub const fn with_restart(mut self, mode: RestartMode) -> Self {
        self.restart = Some(mode);
        self
    }

    /// The restart an exploit emits, or `None` for a fork (see
    /// [`with_restart`](Pb2::with_restart)).
    #[must_use]
    pub const fn restart(&self) -> Option<RestartMode> {
        self.restart
    }

    /// Fits the improvement GP's observation noise from a grid by marginal
    /// likelihood instead of the fixed `1e-6` jitter (default: off). Rewards are
    /// noisy, and a near-noiseless GP chases that noise; the fit costs a
    /// six-times larger hyperparameter grid.
    #[must_use]
    pub const fn with_estimated_noise(mut self, on: bool) -> Self {
        self.estimated_noise = on;
        self
    }

    /// `true` if the GP's noise is fitted (see
    /// [`with_estimated_noise`](Pb2::with_estimated_noise)).
    #[must_use]
    pub const fn estimated_noise(&self) -> bool {
        self.estimated_noise
    }

    /// Measures GP time in decision intervals, `step / interval`, and predicts
    /// the coming interval, instead of rescaling report steps to the observed
    /// span (default: off). Under the rescaling the temporal factor
    /// `(1 − ε)^(|Δt|/2)` never falls below about `0.71` however old a row is;
    /// counted in intervals it discounts each one, so early data can be
    /// forgotten.
    #[must_use]
    pub const fn with_round_time(mut self, on: bool) -> Self {
        self.round_time = on;
        self
    }

    /// `true` if GP time counts intervals (see
    /// [`with_round_time`](Pb2::with_round_time)).
    #[must_use]
    pub const fn round_time(&self) -> bool {
        self.round_time
    }

    /// Reads one improvement observation per interval of every population
    /// trial — consecutive reports at interval multiples, roots included —
    /// instead of one per forked child against its parent's report at the fork
    /// (default: off). A child's first segment starts at its parent's report
    /// one interval before the child's first boundary report: schedulers do
    /// not see the fork step, so this is approximate when the copied
    /// checkpoint is older, and it is skipped under a shrink-and-perturb
    /// [restart](Pb2::with_restart), whose starting state was never measured.
    /// The newest [`MAX_OBSERVATIONS`] rows are kept, as on the default path.
    #[must_use]
    pub const fn with_segments(mut self, on: bool) -> Self {
        self.segments = on;
        self
    }

    /// `true` if observations are per-interval segments (see
    /// [`with_segments`](Pb2::with_segments)).
    #[must_use]
    pub const fn segments(&self) -> bool {
        self.segments
    }

    /// Adds the fitness each segment started from as a GP input, scaled to
    /// `[0, 1]` over the observed starts and the donor's, and predicts at the
    /// donor's current fitness (default: off). Improvement depends on where a
    /// run starts, so without it a good configuration that started low looks
    /// like a bad one. Requires [`with_segments`](Pb2::with_segments); a report
    /// rejects the combination without it.
    #[must_use]
    pub const fn with_start_fitness(mut self, on: bool) -> Self {
        self.start_fitness = on;
        self
    }

    /// `true` if start fitness is a GP input (see
    /// [`with_start_fitness`](Pb2::with_start_fitness)).
    #[must_use]
    pub const fn start_fitness(&self) -> bool {
        self.start_fitness
    }

    /// Treats the parent's and every other member's configuration at this
    /// boundary as pending points of the variance model, and rejects a
    /// rounded proposal that duplicates one of them in favour of the next
    /// ranked candidate (default: off). Through
    /// [`on_population_report`](Scheduler::on_population_report) the proposals
    /// made earlier in the same batch count as well; through
    /// [`on_report`](Scheduler::on_report) the boundary's other exploits are
    /// not visible yet, so siblings of one boundary can still coincide.
    #[must_use]
    pub const fn with_sibling_diversity(mut self, on: bool) -> Self {
        self.sibling_diversity = on;
        self
    }

    /// `true` if boundary configurations repel proposals (see
    /// [`with_sibling_diversity`](Pb2::with_sibling_diversity)).
    #[must_use]
    pub const fn sibling_diversity(&self) -> bool {
        self.sibling_diversity
    }

    /// Confines the explore step to the unit-space box of half-width `radius`
    /// around the parent's configuration (default: the whole space). The
    /// in-run controller's default is `0.2`. A radius outside `(0, 1]` is
    /// rejected when a report uses the scheduler.
    #[must_use]
    pub const fn with_trust_region(mut self, radius: f64) -> Self {
        self.trust_region = Some(radius);
        self
    }

    /// The trust-region half-width, or `None` for the whole space (see
    /// [`with_trust_region`](Pb2::with_trust_region)).
    #[must_use]
    pub const fn trust_region(&self) -> Option<f64> {
        self.trust_region
    }

    /// `true` if any setting is on, which routes the explore step through
    /// [`explore_with_fixes`](Pb2::explore_with_fixes).
    const fn uses_fixes(&self) -> bool {
        self.estimated_noise
            || self.round_time
            || self.segments
            || self.start_fitness
            || self.sibling_diversity
            || self.trust_region.is_some()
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
    /// <code>1..=[MAX_CANDIDATES]</code> bound; refinement rounds are an intentional
    /// caller-selected work count and are not capped here.
    fn validate(&self) -> Result<()> {
        self.validate_interval()?;
        self.validate_horizon()?;
        self.validate_bottom_fraction()?;
        self.validate_top_fraction()?;
        self.validate_restart()?;
        self.validate_beta()?;
        self.validate_start_fitness()?;
        self.validate_trust_region()?;
        self.validate_candidates()
    }

    fn validate_interval(&self) -> Result<()> {
        validate_nonzero(self.interval, "a PB2 interval must be at least 1")
    }

    fn validate_horizon(&self) -> Result<()> {
        validate_nonzero(
            self.horizon.unwrap_or(1),
            "a PB2 horizon must be at least 1: step 0 is the start line, not a final report",
        )
    }

    fn validate_bottom_fraction(&self) -> Result<()> {
        validate_fraction("bottom", self.bottom_fraction)
    }

    fn validate_top_fraction(&self) -> Result<()> {
        validate_fraction("top", self.top_fraction)
    }

    fn validate_restart(&self) -> Result<()> {
        if let Some(mode) = &self.restart {
            mode.validate()?;
        }
        Ok(())
    }

    fn validate_beta(&self) -> Result<()> {
        if let Some(beta) = self.beta
            && (!beta.is_finite() || beta < 0.0)
        {
            return Err(Error::InvalidSpace(format!(
                "PB2 beta must be finite and non-negative, got {beta}"
            )));
        }
        Ok(())
    }

    fn validate_start_fitness(&self) -> Result<()> {
        if self.start_fitness && !self.segments {
            return Err(Error::InvalidSpace(
                "PB2 start fitness needs segment observations: enable with_segments(true)".into(),
            ));
        }
        Ok(())
    }

    fn validate_trust_region(&self) -> Result<()> {
        if let Some(radius) = self.trust_region
            && !(radius.is_finite() && radius > 0.0 && radius <= 1.0)
        {
            return Err(Error::InvalidSpace(format!(
                "PB2 trust region must be finite and in (0, 1], got {radius}"
            )));
        }
        Ok(())
    }

    fn validate_candidates(&self) -> Result<()> {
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
    ///
    /// `batch` holds the proposals made earlier in the same population batch
    /// and the GP fits they used. Every decision extends it, a later proposal
    /// of the batch avoids duplicating an earlier one, and it reuses a
    /// fit of the same observations; under
    /// [`with_sibling_diversity`](Pb2::with_sibling_diversity) the boundary's
    /// members count as well.
    fn decide(
        &self,
        view: &StudyView,
        reporter: &TrialMeta,
        step: u64,
        value: f64,
        batch: &mut Batch,
    ) -> Decision {
        let Some(context) = self.decision_context(view, reporter, step) else {
            return Decision::Continue;
        };
        let direction = context.direction;
        let members = context.members;
        let n_bottom = context.n_bottom;
        let n_top = context.n_top;
        if !self.should_exploit(&members, reporter, step, value, direction, n_bottom) {
            return Decision::Continue;
        }
        let top = Self::top_members(&members, direction, n_top);
        if top.is_empty() {
            return Decision::Continue;
        }

        // One seeded stream for the whole decision (parent choice then the
        // acquisition candidate draw) — reproducible, never ambient entropy.
        let mut rng = seed::rng_from_seed(seed::seed_for(
            reporter.sampler_seed,
            step,
            Stream::Scheduler,
        ));
        let parent = top[rng.random_range(0..top.len())];

        let had_earlier = !batch.earlier.is_empty();
        let mutation = if self.uses_fixes() || had_earlier {
            self.explore_with_fixes(view, parent, step, direction, &members, batch, &mut rng)
        } else {
            self.explore(view, parent, step, &mut batch.fits, &mut rng)
        };
        self.record_batch_proposal(parent, &mutation, &mut batch.earlier);
        match self.restart {
            Some(mode) => Decision::Restart {
                parent: parent.id,
                mutation,
                mode,
            },
            None => Decision::Fork {
                parent: parent.id,
                mutation,
            },
        }
    }

    fn decision_context<'a>(
        &self,
        view: &'a StudyView,
        reporter: &TrialMeta,
        step: u64,
    ) -> Option<DecisionContext<'a>> {
        let [direction] = view.directions() else {
            return None;
        };
        // A terminal report is recorded and ranked against; it never forks.
        if !self.decision_step(step) {
            return None;
        }
        let members = self.members_at_step(view, reporter, step);
        let (n_bottom, n_top) = self.quantile_sizes(members.len())?;
        Some(DecisionContext {
            direction: *direction,
            members,
            n_bottom,
            n_top,
        })
    }

    fn decision_step(&self, step: u64) -> bool {
        step != 0
            && step.is_multiple_of(self.interval)
            && self.horizon.is_none_or(|horizon| step < horizon)
    }

    fn members_at_step<'a>(
        &self,
        view: &'a StudyView,
        reporter: &TrialMeta,
        step: u64,
    ) -> Vec<(&'a FrozenTrial, f64)> {
        // The population that reached this interval (mirrors `Pbt::decide`).
        view.all()
            .filter(|trial| trial.id != reporter.id && shared::occupies_population(trial.state))
            .filter_map(|trial| {
                shared::value_at_step(trial, step, self.obj).map(|value| (trial, value))
            })
            .collect()
    }

    fn quantile_sizes(&self, member_count: usize) -> Option<(usize, usize)> {
        let population = member_count + 1; // + the reporter
        let bottom = shared::quantile_count(self.bottom_fraction, population);
        let top = shared::quantile_count(self.top_fraction, population);
        (bottom > 0 && top > 0).then_some((bottom, top))
    }

    fn is_underperformer(
        &self,
        members: &[(&FrozenTrial, f64)],
        reporter: &TrialMeta,
        step: u64,
        value: f64,
        direction: Direction,
        n_bottom: usize,
    ) -> bool {
        let strictly_better = members
            .iter()
            .filter(|(_, other)| direction.is_better(*other, value))
            .count();
        // Every non-strict policy places the reporter uniformly inside its tie
        // group (mirrors `Pbt::decide`).
        let tied_above = self.tied_above(members, reporter, step, value, direction);
        value.is_nan() || strictly_better + tied_above >= members.len() + 1 - n_bottom
    }

    fn should_exploit(
        &self,
        members: &[(&FrozenTrial, f64)],
        reporter: &TrialMeta,
        step: u64,
        value: f64,
        direction: Direction,
        n_bottom: usize,
    ) -> bool {
        if !self.is_underperformer(members, reporter, step, value, direction, n_bottom) {
            return false;
        }
        // FIRE-PBT: don't exploit a deficit that is within the fitness noise.
        !self.variance_aware || value.is_nan() || !within_fitness_noise(members, value, direction)
    }

    fn tied_above(
        &self,
        members: &[(&FrozenTrial, f64)],
        reporter: &TrialMeta,
        step: u64,
        value: f64,
        direction: Direction,
    ) -> usize {
        if self.ties == TieBreak::Strict {
            return 0;
        }
        let tied = members
            .iter()
            .filter(|(_, other)| {
                !other.is_nan()
                    && !direction.is_better(*other, value)
                    && !direction.is_better(value, *other)
            })
            .count();
        if tied == 0 {
            return 0;
        }
        let decision_seed = seed::seed_for(reporter.sampler_seed, step, Stream::Scheduler);
        let mut draw = seed::rng_from_seed(seed::seed_for(decision_seed, 1, Stream::Scheduler));
        draw.random_range(0..=tied)
    }

    fn top_members<'a>(
        members: &[(&'a FrozenTrial, f64)],
        direction: Direction,
        n_top: usize,
    ) -> Vec<&'a FrozenTrial> {
        // The top set (best `n_top` finite members), mirroring `Pbt::decide`.
        members
            .iter()
            .filter(|(_, value)| !value.is_nan())
            .filter(|(_, value)| {
                members
                    .iter()
                    .filter(|(_, other)| direction.is_better(*other, *value))
                    .count()
                    < n_top
            })
            .map(|(trial, _)| *trial)
            .collect()
    }

    /// Records `mutation` among the batch's earlier proposals so its later
    /// proposals avoid it. Under sibling diversity
    /// [`explore_with_fixes`](Pb2::explore_with_fixes) records it itself.
    fn record_batch_proposal(
        &self,
        parent: &FrozenTrial,
        mutation: &Assignment,
        earlier: &mut Vec<Taken>,
    ) {
        if !self.sibling_diversity
            && let Some(theta) = mutation_theta(parent, &self.frozen, mutation)
        {
            earlier.push(Taken {
                theta,
                params: mutation.clone(),
                start: None,
            });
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
        fits: &mut BatchFits,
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
            self.gp_choose_theta(view, parent, step, &axes, fits, rng)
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
        axes: &[(String, Distribution)],
        fits: &mut BatchFits,
        rng: &mut ChaCha8Rng,
    ) -> Option<Vec<f64>> {
        // The single objective `decide` already required.
        let [direction] = view.directions() else {
            return None;
        };
        let direction = *direction;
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

        let mean_model = fits.fit(false, &times, &thetas, &targets)?;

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
        let variance_model = padded.as_ref().unwrap_or(mean_model);

        let beta = self.beta.unwrap_or_else(|| auto_beta(observations.len()));
        let dim = axes.len();
        let parent_theta = theta_of(parent, axes);

        Some(self.maximize_ucb(
            mean_model,
            variance_model,
            query_time,
            dim,
            beta,
            parent_theta,
            rng,
        ))
    }

    /// The explore step under any setting, or for a batch's later
    /// proposals: candidates ranked by GP-UCB (or seeded perturbations while
    /// the GP is cold or off), inside the trust region, the first whose
    /// rounded configuration is new when sibling diversity is on or the batch
    /// already holds proposals.
    #[expect(
        clippy::too_many_arguments,
        reason = "the explore step reads the view, parent, boundary, direction, the boundary's members, the batch's earlier proposals and fits and the seeded rng"
    )]
    fn explore_with_fixes(
        &self,
        view: &StudyView,
        parent: &FrozenTrial,
        step: u64,
        direction: Direction,
        members: &[(&FrozenTrial, f64)],
        batch: &mut Batch,
        rng: &mut ChaCha8Rng,
    ) -> Assignment {
        let Some(state) = self.exploration_state(view, parent, step, direction, members, batch)
        else {
            return Assignment::new();
        };
        let ranked = self.rank_exploration_candidates(&state, batch, rng);
        let mutation = self.select_exploration_mutation(&state, ranked);
        if self.sibling_diversity {
            batch.earlier.push(Taken {
                theta: snapped_theta(&state.axes, &mutation, &state.parent_theta),
                params: mutation.clone(),
                start: state.donor_start,
            });
        }
        mutation
    }

    fn exploration_state<'a>(
        &self,
        view: &'a StudyView,
        parent: &'a FrozenTrial,
        step: u64,
        direction: Direction,
        members: &[(&FrozenTrial, f64)],
        batch: &Batch,
    ) -> Option<ExplorationState<'a>> {
        let axes = tunable_axes(parent, &self.frozen);
        if axes.is_empty() {
            return None;
        }
        let had_earlier = !batch.earlier.is_empty();
        let parent_theta = theta_of(parent, &axes).unwrap_or_else(|| vec![0.5; axes.len()]);
        let radius = self.trust_region.unwrap_or(1.0);
        let bounds = parent_theta
            .iter()
            .map(|&u| ((u - radius).max(0.0), (u + radius).min(1.0)))
            .collect();
        let donor_start = members
            .iter()
            .find(|(trial, _)| trial.id == parent.id)
            .map(|(_, v)| oriented(*v, direction))
            .filter(|v| v.is_finite());
        let mut taken: Vec<Taken> = if self.sibling_diversity {
            members
                .iter()
                .filter_map(|(trial, value)| {
                    let theta = theta_of(trial, &axes)?;
                    Some(Taken {
                        params: assemble_mutation(&axes, &theta),
                        theta,
                        start: Some(oriented(*value, direction)).filter(|s| s.is_finite()),
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        taken.extend(batch.earlier.iter().cloned());
        Some(ExplorationState {
            view,
            parent,
            step,
            direction,
            axes,
            parent_theta,
            bounds,
            donor_start,
            taken,
            had_earlier,
        })
    }

    fn rank_exploration_candidates(
        &self,
        state: &ExplorationState<'_>,
        batch: &mut Batch,
        rng: &mut ChaCha8Rng,
    ) -> Vec<Vec<f64>> {
        let mut ranked = if self.gp_exploit {
            self.gp_ranked(
                state.view,
                state.parent,
                state.step,
                state.direction,
                &state.axes,
                &state.parent_theta,
                &state.bounds,
                state.donor_start,
                &state.taken,
                &mut batch.fits,
                rng,
            )
        } else {
            None
        }
        .unwrap_or_default();
        if ranked.is_empty() {
            let tries = if self.sibling_diversity || state.had_earlier {
                DUPLICATE_RETRIES
            } else {
                1
            };
            ranked = (0..tries)
                .map(|_| perturb_within(&state.parent_theta, &state.bounds, rng))
                .collect();
        }
        ranked
    }

    fn select_exploration_mutation(
        &self,
        state: &ExplorationState<'_>,
        ranked: Vec<Vec<f64>>,
    ) -> Assignment {
        // Without sibling diversity or earlier proposals the best-ranked
        // candidate wins outright; otherwise the first whose rounded
        // configuration is new, else the best.
        let mut first: Option<Assignment> = None;
        let mut fresh: Option<Assignment> = None;
        for theta in ranked.into_iter().take(DUPLICATE_RETRIES) {
            let mutation = assemble_mutation(&state.axes, &theta);
            if (!self.sibling_diversity && !state.had_earlier)
                || !state.taken.iter().any(|t| t.params == mutation)
            {
                fresh = Some(mutation);
                break;
            }
            first.get_or_insert(mutation);
        }
        fresh
            .or(first)
            .unwrap_or_else(|| assemble_mutation(&state.axes, &state.parent_theta))
    }

    /// Candidate `θ`s ordered by GP-UCB, best first (the refined maximizer,
    /// then the parent's `θ` and the seeded candidates by acquisition), or
    /// `None` while the GP cannot be fitted.
    #[expect(
        clippy::too_many_arguments,
        reason = "the ranked acquisition needs the view, parent, boundary, direction, axes, the parent's θ, the trust-region bounds, the donor's start fitness, the pending configurations, the batch's fits and the seeded rng"
    )]
    fn gp_ranked(
        &self,
        view: &StudyView,
        parent: &FrozenTrial,
        step: u64,
        direction: Direction,
        axes: &[(String, Distribution)],
        parent_theta: &[f64],
        bounds: &[(f64, f64)],
        donor_start: Option<f64>,
        taken: &[Taken],
        fits: &mut BatchFits,
        rng: &mut ChaCha8Rng,
    ) -> Option<Vec<Vec<f64>>> {
        let observations = if self.segments {
            collect_segments(
                view,
                axes,
                self.obj,
                direction,
                self.interval,
                matches!(self.restart, Some(RestartMode::ShrinkPerturb { .. })),
            )
        } else {
            collect_observations(view, axes, self.obj, direction)
        };
        if observations.len() < MIN_OBSERVATIONS {
            return None;
        }

        let interval = step_as_f64(self.interval);
        let (t_min, t_max) = observations
            .iter()
            .map(|o| o.time)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| {
                (lo.min(t), hi.max(t))
            });
        let span = t_max - t_min;
        let time = |t: f64| {
            if self.round_time {
                t / interval
            } else if span > 0.0 {
                (t - t_min) / span
            } else {
                0.0
            }
        };
        let query_time = if self.round_time {
            time(step_as_f64(step)) + 1.0
        } else {
            time(step_as_f64(step))
        };

        let (lo, hi) = observations
            .iter()
            .map(|o| o.start)
            .chain(donor_start)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        let scale = |v: f64| unit_in(v, lo, hi);
        let query_start = self.start_fitness.then(|| donor_start.map_or(0.5, scale));

        let times: Vec<f64> = observations.iter().map(|o| time(o.time)).collect();
        let inputs: Vec<Vec<f64>> = observations
            .iter()
            .map(|o| super::with_start(&o.theta, self.start_fitness.then(|| scale(o.start))))
            .collect();
        let targets: Vec<f64> = observations.iter().map(|o| o.y).collect();
        let gp = fits.fit(self.estimated_noise, &times, &inputs, &targets)?;

        let pending: Vec<Vec<f64>> = pending_thetas(view, parent, axes, self.obj)
            .into_iter()
            .map(|theta| super::with_start(&theta, query_start))
            .chain(taken.iter().map(|t| {
                let own = t.start.map(scale).or(query_start);
                super::with_start(&t.theta, own.filter(|_| self.start_fitness))
            }))
            .collect();
        let padded = gp.with_pending(query_time, &pending);
        let variance = padded.as_ref().unwrap_or(gp);
        let beta = self.beta.unwrap_or_else(|| auto_beta(observations.len()));
        let acquisition = |theta: &[f64]| {
            gp.ucb(
                variance,
                query_time,
                &super::with_start(theta, query_start),
                beta,
            )
        };
        Some(self.rank_by(acquisition, parent_theta, bounds, rng))
    }

    /// Candidate `θ`s inside `bounds` ordered by `acquisition`, best first: the
    /// coordinate-refined maximizer, then the parent's `θ` and the seeded
    /// uniform candidates by score.
    fn rank_by(
        &self,
        acquisition: impl Fn(&[f64]) -> f64,
        parent_theta: &[f64],
        bounds: &[(f64, f64)],
        rng: &mut ChaCha8Rng,
    ) -> Vec<Vec<f64>> {
        let mut scored: Vec<(f64, Vec<f64>)> = Vec::with_capacity(self.candidates + 1);
        scored.push((acquisition(parent_theta), parent_theta.to_vec()));
        for _ in 0..self.candidates {
            let candidate: Vec<f64> = bounds
                .iter()
                .map(|&(lo, hi)| (hi - lo).mul_add(rng.random::<f64>(), lo))
                .collect();
            scored.push((acquisition(&candidate), candidate));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut best_acq, mut best_x) = scored
            .first()
            .cloned()
            .unwrap_or_else(|| (acquisition(parent_theta), parent_theta.to_vec()));
        let mut refine_step = INITIAL_REFINE_STEP.min(self.trust_region.unwrap_or(1.0));
        for _ in 0..self.refinement_rounds {
            for (axis, &(lo, hi)) in bounds.iter().enumerate() {
                for delta in [refine_step, -refine_step] {
                    let mut candidate = best_x.clone();
                    if let Some(slot) = candidate.get_mut(axis) {
                        *slot = (*slot + delta).clamp(lo, hi);
                    }
                    let acq = acquisition(&candidate);
                    if acq > best_acq {
                        best_acq = acq;
                        best_x = candidate;
                    }
                }
            }
            refine_step *= 0.5;
        }
        let mut ranked = Vec::with_capacity(scored.len() + 1);
        ranked.push(best_x);
        ranked.extend(scored.into_iter().map(|(_, theta)| theta));
        ranked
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

fn validate_fraction(name: &str, fraction: f64) -> Result<()> {
    if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
        return Err(Error::InvalidSpace(format!(
            "PB2 {name} fraction must be finite and in [0, 1], got {fraction}"
        )));
    }
    Ok(())
}

fn validate_nonzero(value: u64, message: &str) -> Result<()> {
    if value == 0 {
        return Err(Error::InvalidSpace(message.into()));
    }
    Ok(())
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
        let view = core_scheduler::population_view(study, reports)?;
        let mut batch = Batch::default();
        reports
            .iter()
            .map(|report| {
                self.report_decision(
                    &view,
                    &report.trial,
                    report.step,
                    &report.values,
                    &mut batch,
                )
                .map(|decision| PopulationDecision::new(report.trial.id, decision))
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
        self.report_decision(study, trial, step, values, &mut Batch::default())
    }

    /// `None`: PB2's genealogy lives in storage (parent links + checkpoints), so
    /// the scheduler refits the [`TvGp`] from the [`StudyView`] each
    /// decision and persists nothing — see [the type docs](Pb2#determinism).
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }
}

impl Pb2 {
    /// [`on_report`](Scheduler::on_report)'s validation and decision, with the
    /// proposals and fits made earlier in the same population batch.
    fn report_decision(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
        batch: &mut Batch,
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
        Ok(self.decide(study, trial, step, value, batch))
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
    let mean = values.iter().sum::<f64>() / linalg::count_as_f64(n);
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / linalg::count_as_f64(n);
    let std = var.sqrt();
    oriented(mean, direction) - oriented(value, direction) <= FIRE_MARGIN * std
}

/// PB2's TV-GP-UCB exploration weight `β_t = √(max(floor, c₁·ln(c₂·N)))` for a
/// population of `n` observations (`pb2.py` `UCB`), floored so it is always a
/// small positive number.
pub(super) fn auto_beta(n: usize) -> f64 {
    let radicand = UCB_C1 * (UCB_C2 * linalg::count_as_f64(n)).ln();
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

/// Unit-space coordinates of a partial `mutation` applied to `parent` over its
/// tuned axes; `None` if an axis cannot be encoded.
fn mutation_theta(
    parent: &FrozenTrial,
    frozen: &BTreeSet<String>,
    mutation: &Assignment,
) -> Option<Vec<f64>> {
    let axes = tunable_axes(parent, frozen);
    axes.iter()
        .map(|(name, dist)| {
            let value = mutation.get(name).or_else(|| parent.params.get(name))?;
            dist.to_unit(value).ok()
        })
        .collect()
}

/// Reads the population's `(t, θ) → y` improvement observations along every
/// lineage: for a trial `c` with parent `p` (both occupants with a value), the
/// oriented per-unit-time improvement over `p`'s value at the fork
/// ([`fork_anchor`]), at `c`'s report time, with `c`'s `θ`. Roots contribute
/// nothing (PB2 drops the first `NaN` diff). The newest [`MAX_OBSERVATIONS`]
/// rows are kept ([`keep_newest`]).
fn collect_observations(
    view: &StudyView,
    axes: &[(String, Distribution)],
    obj: usize,
    direction: Direction,
) -> Vec<Observation> {
    let by_id: HashMap<TrialId, &FrozenTrial> = view.all().map(|t| (t.id, t)).collect();
    let mut observations = Vec::new();
    for child in view.all() {
        if !shared::occupies_population(child.state) {
            continue;
        }
        let Some(parent_id) = child.parent else {
            continue;
        };
        let Some(parent) = by_id.get(&parent_id) else {
            continue;
        };
        let (Some((t_c, v_c)), Some((t_p, v_p))) =
            (last_report(child, obj), fork_anchor(parent, child, obj))
        else {
            continue;
        };
        // Steps are finite integers, so `dt` is never NaN; a non-positive `dt`
        // (a child reporting off its parent's step axis) contributes no
        // improvement row.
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
            start: oriented(v_p, direction),
        });
    }
    keep_newest(&mut observations);
    observations
}

/// Keeps the newest [`MAX_OBSERVATIONS`] of `observations`, which arrive in
/// trial-number order with each trial's rows in step order: the rows with the
/// latest report steps, and at the cut-off step those of the higher trial
/// numbers. A list within the window is left as it is.
fn keep_newest(observations: &mut Vec<Observation>) {
    if observations.len() > MAX_OBSERVATIONS {
        // Reversed first, the stable sort breaks a step tie toward the higher
        // trial number.
        observations.reverse();
        observations.sort_by(|a, b| b.time.total_cmp(&a.time));
        observations.truncate(MAX_OBSERVATIONS);
    }
}

/// The parent report a forked `child`'s improvement is measured from: the
/// parent's `(step, value)` at the fork, for objective `obj`.
///
/// Schedulers do not see the fork step, but a child continues its parent's
/// absolute step axis — it first reports at the fork step plus its own
/// progress, past the fork
/// ([`TrialCtx::parent_step`](atune_core::objective::TrialCtx::parent_step))
/// — while the parent may keep training and reporting after the fork. So the
/// anchor is the parent's latest report strictly before the child's first:
/// the parent's last report when that comes first (a parent that stopped at
/// the fork, read exactly as before), otherwise its latest earlier one. That
/// is the fork-time report unless the parent also reported between the fork
/// and the child's first report. A parent with no report before the child's
/// first falls back to its last report; `None` if that has no `obj` value.
fn fork_anchor(parent: &FrozenTrial, child: &FrozenTrial, obj: usize) -> Option<(u64, f64)> {
    let last = last_report(parent, obj)?;
    match child.intermediates.first() {
        Some(&Intermediate { step: first, .. }) if last.0 >= first => parent
            .intermediates
            .iter()
            .rev()
            .filter(|Intermediate { step, .. }| *step < first)
            .find_map(|Intermediate { step, values }| values.get(obj).map(|v| (*step, *v)))
            .or(Some(last)),
        _ => Some(last),
    }
}

/// [`Pb2::with_segments`]'s observations: for every population trial, one row
/// per consecutive pair of reports at interval multiples — `θ` the trial's,
/// `t` the later step, `y` the oriented improvement per unit, `start` the
/// earlier oriented value. A forked child's first pair starts at its parent's
/// report one interval before the child's first boundary, unless
/// `skip_fork_anchor` (a shrink-and-perturb restart's start was never
/// measured). The newest [`MAX_OBSERVATIONS`] rows are kept
/// ([`keep_newest`]).
fn collect_segments(
    view: &StudyView,
    axes: &[(String, Distribution)],
    obj: usize,
    direction: Direction,
    interval: u64,
    skip_fork_anchor: bool,
) -> Vec<Observation> {
    let by_id: HashMap<TrialId, &FrozenTrial> = view.all().map(|t| (t.id, t)).collect();
    let mut observations = Vec::new();
    for trial in view.all() {
        if !shared::occupies_population(trial.state) {
            continue;
        }
        let Some(theta) = theta_of(trial, axes) else {
            continue;
        };
        let boundary: Vec<(u64, f64)> = trial
            .intermediates
            .iter()
            .filter(|Intermediate { step, .. }| *step > 0 && step.is_multiple_of(interval))
            .filter_map(|Intermediate { step, values }| values.get(obj).map(|v| (*step, *v)))
            .collect();
        let anchor = if skip_fork_anchor {
            None
        } else {
            trial
                .parent
                .and_then(|id| by_id.get(&id))
                .zip(boundary.first())
                .and_then(|(parent, &(first, _))| {
                    let at = first.checked_sub(interval).filter(|at| *at > 0)?;
                    shared::value_at_step(parent, at, obj).map(|v| (at, v))
                })
        };
        let mut previous = anchor;
        for &(step, value) in &boundary {
            if let Some((from, start)) = previous
                && step > from
                && value.is_finite()
                && start.is_finite()
            {
                let (to_v, from_v) = (oriented(value, direction), oriented(start, direction));
                let y = (to_v - from_v) / (step_as_f64(step) - step_as_f64(from));
                if y.is_finite() {
                    observations.push(Observation {
                        time: step_as_f64(step),
                        theta: theta.clone(),
                        y,
                        start: from_v,
                    });
                }
            }
            previous = Some((step, value));
        }
    }
    keep_newest(&mut observations);
    observations
}

/// `value`'s position in `[lo, hi]`, clamped to `[0, 1]`; `0.5` for an empty
/// or non-finite range. Halves first when the span overflows.
fn unit_in(value: f64, lo: f64, hi: f64) -> f64 {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return 0.5;
    }
    let span = hi - lo;
    let unit = if span.is_finite() {
        (value - lo) / span
    } else {
        (0.5 * value - 0.5 * lo) / (0.5 * hi - 0.5 * lo)
    };
    unit.clamp(0.0, 1.0)
}

/// The unit coordinates of a rounded `mutation` over `axes`, each missing or
/// unencodable axis falling back to `fallback`'s coordinate.
fn snapped_theta(
    axes: &[(String, Distribution)],
    mutation: &Assignment,
    fallback: &[f64],
) -> Vec<f64> {
    axes.iter()
        .zip(fallback)
        .map(|((name, dist), &u)| {
            mutation
                .get(name)
                .and_then(|value| dist.to_unit(value).ok())
                .unwrap_or(u)
        })
        .collect()
}

/// PB2's warmup move inside `bounds`: each axis shifted by
/// `±PERTURB_UNIT_STEP` (a seeded coin per axis), clamped to its bound.
fn perturb_within(theta: &[f64], bounds: &[(f64, f64)], rng: &mut ChaCha8Rng) -> Vec<f64> {
    theta
        .iter()
        .zip(bounds)
        .map(|(&u, &(lo, hi))| {
            let delta = if rng.random::<bool>() {
                PERTURB_UNIT_STEP
            } else {
                -PERTURB_UNIT_STEP
            };
            (u + delta).clamp(lo, hi)
        })
        .collect()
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
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
mod exploit_boundary_tests {
    use super::{Pb2, validate_fraction};
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::scheduler::{Decision, Scheduler};
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState};

    fn trial(number: u64) -> FrozenTrial {
        FrozenTrial::new(
            TrialId::new(number),
            TrialNumber::new(number),
            StudyId::new(1),
            0,
        )
    }

    #[test]
    fn reporter_at_the_exploit_quantile_boundary_is_underperforming() {
        let trials: Vec<_> = (0..9).map(trial).collect();
        let members: Vec<_> = trials
            .iter()
            .zip(0..9)
            .map(|(trial, value)| (trial, f64::from(value)))
            .collect();
        let reporter = TrialMeta::new_with_study_seed(TrialId::new(99), TrialNumber::new(99), 42);
        let scheduler = Pb2::try_new(2).unwrap();

        // Ten ranks, bottom fraction 0.2: exactly eight members are strictly
        // better than this reporter, meeting the exploit cutoff.
        assert!(scheduler.is_underperformer(&members, &reporter, 2, 8.0, Direction::Minimize, 2,));
    }

    #[test]
    fn variance_aware_exploit_skips_noise_but_keeps_real_deficits() {
        let trials: Vec<_> = (0..4).map(trial).collect();
        let members: Vec<_> = trials.iter().zip([10.0, 12.0, 13.0, 40.0]).collect();
        let reporter = TrialMeta::new_with_study_seed(TrialId::new(99), TrialNumber::new(99), 42);
        let scheduler = Pb2::try_new(2)
            .unwrap()
            .with_bottom_fraction(0.75)
            .with_variance_aware(true);

        assert!(!scheduler.should_exploit(&members, &reporter, 2, 11.0, Direction::Maximize, 4,));
        assert!(scheduler.should_exploit(&members, &reporter, 2, -30.0, Direction::Maximize, 4,));
    }

    #[test]
    fn disabled_exploit_or_donor_quantile_continues_through_report() {
        let mut view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
        for number in 0_u32..4 {
            let mut member = trial(u64::from(number));
            member.state = TrialState::Complete;
            member.intermediates = vec![Intermediate {
                step: 2,
                values: vec![f64::from(number)],
            }];
            view.upsert(member);
        }
        let reporter = TrialMeta::new_with_study_seed(TrialId::new(99), TrialNumber::new(99), 42);
        let positive = Pb2::try_new(2).unwrap().with_gp_exploit(false);
        assert!(matches!(
            positive.on_report(&view, &reporter, 2, &[99.0]).unwrap(),
            Decision::Fork { .. }
        ));

        for disabled in [
            Pb2::try_new(2)
                .unwrap()
                .with_bottom_fraction(0.0)
                .with_gp_exploit(false),
            Pb2::try_new(2)
                .unwrap()
                .with_top_fraction(0.0)
                .with_gp_exploit(false),
        ] {
            assert_eq!(
                disabled.on_report(&view, &reporter, 2, &[99.0]).unwrap(),
                Decision::Continue
            );
        }
    }

    #[test]
    fn non_finite_fraction_is_rejected_at_report_boundary() {
        let view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
        let reporter = TrialMeta::new_with_study_seed(TrialId::new(99), TrialNumber::new(99), 42);
        for scheduler in [
            Pb2::try_new(2)
                .unwrap()
                .with_bottom_fraction(f64::NEG_INFINITY),
            Pb2::try_new(2).unwrap().with_top_fraction(f64::NAN),
        ] {
            let _ = scheduler
                .on_report(&view, &reporter, 2, &[1.0])
                .expect_err("non-finite fractions are invalid at the report boundary");
        }
    }

    #[test]
    fn zero_donor_quantile_has_no_quantile_sizes() {
        let scheduler = Pb2::try_new(2).unwrap().with_top_fraction(0.0);

        assert_eq!(scheduler.quantile_sizes(4), None);
    }

    #[test]
    fn finite_fraction_outside_unit_interval_is_rejected() {
        assert!(validate_fraction("bottom", -0.1).is_err());
        assert!(validate_fraction("top", 1.1).is_err());
    }
}
