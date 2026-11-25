//! PBT — population-based training.
//!
//! [`Pbt`] is the first scheduler with **fork rights**
//! (*a population is just N concurrent trials plus a scheduler with fork
//! rights*): at a fixed interval each trial that
//! reports is ranked against the population, and an underperformer **exploits** a top
//! performer (copies its parameters and checkpoint via a [`Decision::Fork`]) and
//! **explores** (perturbs the copied **scalar** hyperparameters). The whole
//! public contract — the algorithm, the checkpoint contract the objective must
//! honour, the execution model and its one honestly-reported seam limitation, the
//! single-seed scope, and the determinism statement — lives on the [`Pbt`] type.
// Design provenance:
// the scheduler and execution models — `docs/extending/scheduler.md`, `docs/extending/objective-and-executor.md`.

use super::api::{
    Decision, FanReportMode, PopulationDecision, PopulationReport, PopulationReportMode, Scheduler,
    SchedulerState,
};
use super::rung;
use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::sampler;
use crate::seed::{self, Stream};
use crate::space::{Assignment, Distribution, ParamValue};
use crate::study_data::RestartMode;
use crate::trial::{FrozenTrial, TrialMeta};
use crate::view::StudyView;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use std::cell::OnceCell;
use std::collections::BTreeSet;

/// The default **exploit** quantile: the bottom 20% of the population exploit
/// (Jaderberg et al., 2017).
pub const DEFAULT_BOTTOM_FRACTION: f64 = 0.2;

/// The default **top** quantile: an exploit copies a random member of the best
/// 20% (Jaderberg et al., 2017).
pub const DEFAULT_TOP_FRACTION: f64 = 0.2;

/// The default multiplicative perturbation applied when exploring *down*.
pub const DEFAULT_PERTURB_DOWN: f64 = 0.8;

/// The default multiplicative perturbation applied when exploring *up*.
pub const DEFAULT_PERTURB_UP: f64 = 1.2;

/// How [`Pbt`] ranks a reporter against population members that reported
/// exactly the same value at the same interval.
///
/// The default, [`Strict`](TieBreak::Strict), is the historical behavior and
/// changing it needs a version decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TieBreak {
    /// Only **strictly** better members count against the reporter, so a trial
    /// tied with the field is never an underperformer. A population that
    /// reports one shared value — a sparse reward still at zero — never
    /// exploits.
    #[default]
    Strict,
    /// The reporter takes a uniformly drawn position inside its tie group, so
    /// a fully tied population exploits its bottom quantile in expectation.
    /// The draw comes from a stream derived from the reporting trial's seed and
    /// the step, separate from the parent and perturbation draws, so it is
    /// reproducible single-worker and leaves those draws unchanged.
    Seeded,
}

/// How a scalar hyperparameter is perturbed during the **explore** step.
/// This enum may gain variants; downstream matches must handle unknown variants.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Perturb {
    /// Multiply each scalar by one of two factors, chosen per parameter by the
    /// seeded RNG (Jaderberg et al.: `0.8` or `1.2`). Integer parameters are
    /// scaled, rounded to the nearest integer, and — like floats — clamped back
    /// into the parameter's recorded bounds so a fork never leaves the search
    /// space. `down` must be finite and in `(0, 1)` and `up` finite and greater
    /// than `1`; malformed public enum values are rejected when a report uses
    /// the scheduler.
    Factors {
        /// The downward factor (`< 1` narrows/shrinks).
        down: f64,
        /// The upward factor (`> 1` widens/grows).
        up: f64,
    },
}

impl Default for Perturb {
    /// [`DEFAULT_PERTURB_DOWN`] and [`DEFAULT_PERTURB_UP`].
    fn default() -> Self {
        Self::Factors {
            down: DEFAULT_PERTURB_DOWN,
            up: DEFAULT_PERTURB_UP,
        }
    }
}

impl Perturb {
    /// Multiply each scalar by `down` or `up`, chosen at random per parameter.
    #[must_use]
    pub const fn new_with_factors(down: f64, up: f64) -> Self {
        Self::Factors { down, up }
    }

    /// Checks the multiplicative explore factors at the fallible scheduler
    /// boundary. `down` must genuinely shrink and `up` must genuinely widen;
    /// accepting either direction as a zero/identity factor would silently
    /// change the PBT explore contract.
    fn validate(self) -> Result<()> {
        match self {
            Self::Factors { down, up }
                if down.is_finite() && down > 0.0 && down < 1.0 && up.is_finite() && up > 1.0 =>
            {
                Ok(())
            }
            Self::Factors { down, up } => Err(Error::InvalidSpace(format!(
                "PBT perturb factors must be finite with 0 < down < 1 < up, got down={down}, up={up}"
            ))),
        }
    }

    /// Builds the fork **mutation**: the perturbed **scalar** parameters of
    /// `parent`, minus anything `frozen` names.
    ///
    /// Only [`F64`](ParamValue::F64) and [`I64`](ParamValue::I64) parameters are
    /// perturbed. [`Cat`](ParamValue::Cat)/[`Bool`](ParamValue::Bool) parameters
    /// are shape parameters and are **omitted** from the mutation entirely, so
    /// the child inherits them verbatim and the loop's scalar-only fork guard
    /// always accepts the result. Each perturbed
    /// value is clamped to the parameter's recorded
    /// [`Distribution`](crate::space::Distribution) bounds.
    ///
    /// A name in `frozen` ([`Pbt::with_frozen`]) is skipped **before** its
    /// perturbation draw, so it is likewise absent from the mutation and the
    /// child inherits the parent's value verbatim.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] when a selected scalar perturbation overflows its
    /// numeric representation.
    fn mutate(
        self,
        parent: &FrozenTrial,
        frozen: &BTreeSet<String>,
        rng: &mut ChaCha8Rng,
    ) -> Result<Assignment> {
        let mut mutation = Assignment::new();
        for (name, value) in &parent.params {
            if frozen.contains(name) {
                continue;
            }
            if let Some(perturbed) =
                self.perturb_one(*value, parent.distributions.get(name), rng)?
            {
                mutation.insert(name.clone(), perturbed);
            }
        }
        Ok(mutation)
    }

    /// Perturbs one parameter, or `None` for a shape parameter left untouched.
    fn perturb_one(
        self,
        value: ParamValue,
        dist: Option<&Distribution>,
        rng: &mut ChaCha8Rng,
    ) -> Result<Option<ParamValue>> {
        match self {
            Self::Factors { down, up } => {
                let factor = if rng.random::<bool>() { up } else { down };
                match value {
                    ParamValue::F64(x) => {
                        let scaled = x * factor;
                        if !scaled.is_finite() {
                            return Err(Error::InvalidSpace(format!(
                                "PBT perturb overflow for float value {x} and factor {factor}"
                            )));
                        }
                        Ok(Some(onto_support(
                            ParamValue::F64(clamp_f64(scaled, dist)),
                            dist,
                        )))
                    }
                    ParamValue::I64(x) => Ok(Some(onto_support(
                        ParamValue::I64(clamp_i64(scale_int(x, factor)?, dist)),
                        dist,
                    ))),
                    // Shape parameters are never perturbed (resume-blocked).
                    ParamValue::Cat(_) | ParamValue::Bool(_) => Ok(None),
                }
            }
        }
    }
}

/// `i64::MIN` as f64: exactly -2^63.
const I64_MIN_F64: f64 = -9.223_372_036_854_776e18;
/// The exclusive f64 upper bound of `i64`: exactly 2^63.
const I64_MAX_EXCLUSIVE_F64: f64 = 9.223_372_036_854_776e18;

/// Scales an integer hyperparameter by `factor`, rounding to the nearest integer.
///
/// The conversion is checked before narrowing, so a runaway factor cannot be
/// silently saturated into a different integer; the caller then clamps the
/// representable result to the parameter's bounds.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "the hyperparameter integer is converted through f64 for factor arithmetic; range checks run before the final narrowing cast"
)]
fn scale_int(value: i64, factor: f64) -> Result<i64> {
    let scaled = value as f64 * factor;
    if !scaled.is_finite() {
        return Err(Error::InvalidSpace(format!(
            "PBT perturb overflow for integer value {value} and factor {factor}"
        )));
    }
    let rounded = scaled.round();
    // `i64::MAX as f64` rounds to 2^63, which is not representable as an i64;
    // use a strict upper bound so the saturating `as` conversion cannot silently
    // turn an unrepresentable mutation into a different requested value.
    if !(I64_MIN_F64..I64_MAX_EXCLUSIVE_F64).contains(&rounded) {
        return Err(Error::InvalidSpace(format!(
            "PBT perturb result {rounded} is outside the i64 range"
        )));
    }
    Ok(rounded as i64)
}

/// Clamps a perturbed float to its `Float` distribution bounds, if known.
fn clamp_f64(value: f64, dist: Option<&Distribution>) -> f64 {
    match dist {
        Some(Distribution::Float { low, high, .. }) if low <= high => value.clamp(*low, *high),
        _ => value,
    }
}

/// Moves a clamped perturbation onto its distribution's step grid.
///
/// Clamping keeps a value inside the bounds, but a stepped float or integer
/// (a [`Grid`](crate::sampler::Grid) space, say) also needs it on a grid
/// point, or the fork child's parameter is outside its own support and the
/// first suggest refuses it. A value already in the support is returned
/// unchanged, so continuous parameters keep their exact scaled value; an
/// off-grid one goes through `to_unit`/`from_unit`, whose snap is the one
/// every sampler uses. A value the distribution cannot map (a kind mismatch)
/// is left as it was.
fn onto_support(value: ParamValue, dist: Option<&Distribution>) -> ParamValue {
    match dist {
        Some(dist) if !dist.contains(&value) => dist
            .to_unit(&value)
            .and_then(|unit| dist.from_unit(unit))
            .unwrap_or(value),
        _ => value,
    }
}

/// Clamps a perturbed integer to its `Int` distribution bounds, if known.
fn clamp_i64(value: i64, dist: Option<&Distribution>) -> i64 {
    match dist {
        Some(Distribution::Int { low, high, .. }) if low <= high => value.clamp(*low, *high),
        _ => value,
    }
}

/// Population-based training: exploit-and-explore at a fixed interval — the
/// guide's [population-based training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)
/// runs one end to end.
///
/// A population of trials trains in parallel; at a fixed **interval** (in the
/// study's [`ResourceUnit`](crate::study::ResourceUnit)) each trial that reports
/// is ranked against the population, and an **underperformer** (in the worst
/// [`bottom_fraction`](Pbt::with_bottom_fraction)) is told to **exploit and
/// explore**:
///
/// - **exploit** — copy a randomly chosen **top performer** (from the best
///   [`top_fraction`](Pbt::with_top_fraction)): its parameters *and* its
///   checkpoint reference. That is a [`Decision::Fork`] whose `parent` is the top
///   trial, so the child resumes from the parent's checkpoint;
/// - **explore** — perturb the exploited **scalar** hyperparameters (a learning
///   rate, an entropy coefficient) by a documented factor
///   ([`Perturb`]); these become the fork
///   [`mutation`](Decision::Fork). **Shape** parameters (categorical/boolean) are
///   never perturbed — they change the model's architecture and the parent
///   checkpoint would not load into a differently-shaped model, which is why
///   the loop refuses a shape mutation.
///
/// # Frozen parameters — the scalar shape trap
///
/// "Shape parameter" and "categorical" are **not** the same set, and conflating
/// them is a live footgun. The skip rule above is typed: `Cat`/`Bool` are never
/// perturbed. But a network width is usually declared as an **integer**
/// (`int(64, 512)`), and PBT perturbs integers — so a fork would hand the child
/// a different architecture and the parent checkpoint would refuse to load into
/// it (oniro fails the resume with `checkpoint load incomplete`). The loop's
/// scalar-only guard does not catch
/// this: the mutation *is* scalar.
///
/// [`with_frozen`](Pbt::with_frozen) is the fix — an explicit list of parameter
/// names PBT must never perturb:
///
/// ```
/// use atune_core::scheduler::Pbt;
///
/// // `sac.hidden` is an Int, so it would otherwise be perturbed; freezing it
/// // makes every fork child inherit the parent's width verbatim.
/// let pbt = Pbt::try_new(1_000)?.with_frozen(["sac.hidden"]);
/// assert_eq!(pbt.frozen().collect::<Vec<_>>(), ["sac.hidden"]);
/// # Ok::<(), atune_core::Error>(())
/// ```
///
/// Freezing is deliberately *not* the same as removing the parameter from the
/// search space: the sampler still tunes it **across** trials, which is sound
/// (one trial's segments all share one configuration); only perturbing it **on a
/// fork**, where a checkpoint crosses the boundary, is not.
///
/// A trial **above** the exploit quantile just [continues](Decision::Continue).
/// PBT thereby learns a hyperparameter **schedule**: a lineage can carry one
/// learning rate early and, through a later exploit-and-explore, inherit and
/// perturb it to another — an adaptation no single fixed value achieves.
///
/// # The checkpoint contract the objective must honour
///
/// Exploit is only *real* if there is a checkpoint to copy. A PBT objective is
/// therefore expected to
/// [`record_checkpoint`](crate::objective::TrialCtx::record_checkpoint) at each
/// interval (an specialized workloads-dir path, an artifact id — `atune` stores the
/// reference, never the bytes). A forked child then
/// receives that reference through
/// [`parent_checkpoint`](crate::objective::TrialCtx::parent_checkpoint) — for a
/// [`Subprocess`](crate::exec::Subprocess) child, as the
/// [`ENV_CHECKPOINT`](crate::exec::ENV_CHECKPOINT) environment variable — and is
/// expected to warm-restart from it. If an objective records no checkpoint,
/// exploit degrades gracefully to *copy the parameters only* (a cold start with
/// the winning configuration); nothing panics.
///
/// # The execution model, and one seam limitation reported honestly
///
/// PBT works against today's oniro through the chained
/// `run_training(steps = interval)` → `run_training_resume` model: a trial
/// trains toward the interval,
/// [`record_checkpoint`](crate::objective::TrialCtx::record_checkpoint)s and
/// [`report`](crate::objective::TrialCtx::report)s there; PBT ranks it; the child
/// it forks resumes the winner. The population at a decision is every trial
/// that has reported at that step and is still rankable — running and paused
/// trials *and* finished ones alike (see
/// [pruned members](Pbt#pruned-members-and-small-populations)) — so it
/// accumulates over the study rather than being capped by
/// [`parallelism(N)`](crate::study::StudyBuilder::parallelism); a
/// single-threaded run forks once enough trials have crossed the same
/// aligned step. Parallelism decides how much of the population is alive at
/// once, not how large it is.
///
/// **The one limitation.** The frozen [`Decision`] cannot both *stop* the
/// reporting underperformer **and** *fork* a replacement in a single answer: a
/// [`Fork`](Decision::Fork) deliberately does **not** stop the trial that
/// emitted it — it spawns a *sibling*. So `atune`'s PBT
/// does not overwrite an underperformer *in place* the way the canonical
/// algorithm does; it adds the exploit child and lets the underperformer run out
/// its own segment. Over a run the exploit children dominate the population (they
/// carry the winning configurations forward), so the search is sound, but a true
/// in-place replacement would want a small **additive** seam — a companion
/// [`Command`](crate::scheduler::Command) that stops the parent, emitted
/// alongside the fork. This is reported, not silently worked around.
///
/// # Pruned members and small populations
///
/// A trial occupies the population by its state:
/// [`Running`](crate::trial::TrialState::Running),
/// [`Paused`](crate::trial::TrialState::Paused),
/// [`Complete`](crate::trial::TrialState::Complete) and
/// [`Pruned`](crate::trial::TrialState::Pruned) trials rank at every step they
/// reported, and [`Failed`](crate::trial::TrialState::Failed) and
/// [`Waiting`](crate::trial::TrialState::Waiting) trials never do. A pruned
/// trial therefore stays eligible, because pruning ends its training, not the
/// measurements it already reported: when it is among the best at a step it can
/// be the donor whose parameters and checkpoint an exploit copies.
///
/// Both quantiles count whole trials, rounded down, over the population at the
/// step with the reporter included: of `n` trials, the worst
/// `floor(bottom_fraction · n)` may exploit and the best
/// `floor(top_fraction · n)` may be copied
/// ([`with_bottom_fraction`](Pbt::with_bottom_fraction),
/// [`with_top_fraction`](Pbt::with_top_fraction)). While either count is zero
/// every report [continues](Decision::Continue), so a baseline forms before
/// anything is copied. With the default fractions of 0.2, a population of four
/// or fewer never exploits, and the first exploit at a step needs five trials
/// to have reported there. A nonzero fraction `f` names nobody until at least
/// `1/f` trials have; a zero fraction names nobody at all, so no report
/// exploits.
///
/// # Single-seed vs multi-seed
///
/// This is **single-seed** PBT: it works directly on the
/// [`Fork`](Decision::Fork)/checkpoint seam, where each trial is one evaluation
/// and streams a value per [`report`](crate::objective::TrialCtx::report). A
/// *fanned* population receives deterministic aligned aggregates only after all
/// replicates finish a fan. PBT can therefore fork at aggregate report
/// intervals, but cannot make a per-replicate decision. With
/// [`fan_sync_steps`](crate::study::StudyBuilder::fan_sync_steps) at its
/// interval boundaries it receives each boundary's aggregate before any
/// replicate trains past it, so it can fork there; the child resolves the
/// parent's per-replicate checkpoints when it is claimed, as a single-seed
/// child does.
///
/// # Determinism
///
/// Single-worker PBT with a fixed seed is **reproducible**: the population a
/// decision reads is the ask-time [`StudyView`], the exploited top performer is
/// chosen by an RNG seeded from the reporting trial's derived seed and the step
/// (never ambient entropy), and the perturbation draws from the same RNG. Under
/// [`parallelism`](crate::study::StudyBuilder::parallelism) the population at each
/// interval depends on completion order, so — exactly like every
/// history-dependent scheduler ([where determinism
/// stops](https://andrejorsula.github.io/atune/latest/concepts/determinism/)) — a PBT study is
/// **replayable, not pre-determined**. The genealogy is fully **reconstructable
/// from storage** (parent links + the recorded parameters, read through
/// [`Study::lineage`](crate::study::Study::lineage)), so PBT keeps **no persistent
/// scheduler state** — [`state`](Scheduler::state) is `None`, like ASHA's rung
/// tables are recomputed from the view.
///
/// ```
/// use atune_core::scheduler::Pbt;
///
/// // Decide every 10 resource units; Jaderberg defaults (bottom/top 20%,
/// // perturb by 0.8 / 1.2).
/// let pbt = Pbt::try_new(10)?;
/// assert_eq!(pbt.interval(), 10);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Pbt {
    /// The interval, in the study's [`ResourceUnit`](crate::study::ResourceUnit),
    /// at which the population is ranked.
    interval: u64,
    /// The fraction of the population that exploits (the worst
    /// `bottom_fraction`).
    bottom_fraction: f64,
    /// The fraction of the population an exploit may copy (the best
    /// `top_fraction`).
    top_fraction: f64,
    /// How the exploited scalar hyperparameters are perturbed.
    perturb: Perturb,
    /// Parameter names the explore step must never perturb (see
    /// [the type docs](Pbt#frozen-parameters--the-scalar-shape-trap)).
    frozen: BTreeSet<String>,
    /// Which objective dimension to rank by.
    obj: usize,
    /// The trials' final report step, if declared: a report at or past it is
    /// terminal and never forks.
    horizon: Option<u64>,
    /// How a reporter ranks against members with exactly its value.
    ties: TieBreak,
    /// The restart an exploit emits instead of a fork, if configured.
    restart: Option<RestartMode>,
}

impl Pbt {
    /// Builds a PBT scheduler that decides every `interval` resource units, with
    /// the Jaderberg defaults ([`DEFAULT_BOTTOM_FRACTION`],
    /// [`DEFAULT_TOP_FRACTION`], [`Perturb::default`]).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `interval` is `0` — an interval of zero would
    /// gate every trial before it has run, exactly as a rung at step 0 does
    /// ([`RungLadder::try_new`](crate::scheduler::RungLadder::try_new)).
    pub fn try_new(interval: u64) -> Result<Self> {
        if interval == 0 {
            return Err(Error::InvalidSpace(
                "a PBT interval must be >= 1: an interval of 0 would rank every trial before it \
                 has trained"
                    .into(),
            ));
        }
        Ok(Self {
            interval,
            bottom_fraction: DEFAULT_BOTTOM_FRACTION,
            top_fraction: DEFAULT_TOP_FRACTION,
            perturb: Perturb::default(),
            frozen: BTreeSet::new(),
            obj: 0,
            horizon: None,
            ties: TieBreak::Strict,
            restart: None,
        })
    }

    /// Sets the **exploit** quantile — the worst `fraction` of the population
    /// exploit (finite values clamped to `[0, 1]`; `0` disables exploiting).
    /// A non-finite value is retained and rejected when a report uses the
    /// scheduler.
    #[must_use]
    pub fn with_bottom_fraction(mut self, fraction: f64) -> Self {
        self.bottom_fraction = sampler::clamp_finite_probability(fraction, fraction);
        self
    }

    /// Sets the **top** quantile — an exploit copies a random member of the best
    /// `fraction` (finite values clamped to `[0, 1]`; `0` disables exploiting).
    /// A non-finite value is retained and rejected when a report uses the
    /// scheduler.
    #[must_use]
    pub fn with_top_fraction(mut self, fraction: f64) -> Self {
        self.top_fraction = sampler::clamp_finite_probability(fraction, fraction);
        self
    }

    /// Sets the explore perturbation (default [`Perturb::default`]).
    #[must_use]
    pub const fn with_perturb(mut self, perturb: Perturb) -> Self {
        self.perturb = perturb;
        self
    }

    /// Names parameters the explore step must **never** perturb, so a fork child
    /// inherits the parent's value for them verbatim.
    ///
    /// This is the escape hatch for a **scalar shape parameter** — a network
    /// width declared as `int(64, 512)`, a layer count — which the typed
    /// `Cat`/`Bool` skip rule cannot recognise and which makes the parent
    /// checkpoint unloadable in the child
    /// (see [the type docs](Pbt#frozen-parameters--the-scalar-shape-trap)). Names
    /// are matched exactly against the parameter names the trial recorded; a name
    /// that no trial carries is simply inert.
    ///
    /// Calling it twice **adds** to the set rather than replacing it, so a caller
    /// may combine a hand-written name with a list a helper computed.
    ///
    /// # Determinism
    ///
    /// A frozen parameter is skipped *before* its perturbation draw, so freezing
    /// one shifts the (still fully deterministic, still seed-derived) draw
    /// sequence of the parameters after it. The empty default therefore leaves
    /// every pre-existing study byte-identical.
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

    /// Selects which objective dimension PBT ranks by (default `0`).
    #[must_use]
    pub const fn with_objective(mut self, obj: usize) -> Self {
        self.obj = obj;
        self
    }

    /// Declares `final_step`, the resource step at which every trial ends.
    ///
    /// A report at or past it is **terminal**: the study records it like any
    /// other report, and other members still rank against its value, but the
    /// reporter is never forked — a child forked there would have nothing left
    /// to train. That lets an objective report its final segment instead of
    /// leaving it unreported to avoid a useless fork. Without a horizon (the
    /// default) PBT cannot tell a final report from an interior one and treats
    /// every interval boundary alike. A `final_step` of `0` is rejected when a
    /// report uses the scheduler.
    #[must_use]
    pub const fn with_horizon(mut self, final_step: u64) -> Self {
        self.horizon = Some(final_step);
        self
    }

    /// Sets how a reporter ranks against members tied with its value (default
    /// [`TieBreak::Strict`]).
    #[must_use]
    pub const fn with_tie_break(mut self, ties: TieBreak) -> Self {
        self.ties = ties;
        self
    }

    /// The declared final report step, if any (see
    /// [`with_horizon`](Pbt::with_horizon)).
    #[must_use]
    pub const fn horizon(&self) -> Option<u64> {
        self.horizon
    }

    /// The tie policy (see [`with_tie_break`](Pbt::with_tie_break)).
    #[must_use]
    pub const fn tie_break(&self) -> TieBreak {
        self.ties
    }

    /// Makes every exploit a [`Restart`](Decision::Restart) in `mode` instead
    /// of a [`Fork`](Decision::Fork) (default: fork).
    ///
    /// The donor and the explore mutation are chosen exactly as for a fork, so
    /// the seeded choice of who exploits whom does not change; only what the
    /// child does with the donor's state does. A
    /// [`RestartMode::Fresh`] child re-initializes with the donor's mutated
    /// configuration and no checkpoint; a [`RestartMode::ShrinkPerturb`] child
    /// loads the donor's checkpoint and shrinks and perturbs it. An invalid
    /// mode is rejected when a report uses the scheduler.
    #[must_use]
    pub const fn with_restart(mut self, mode: RestartMode) -> Self {
        self.restart = Some(mode);
        self
    }

    /// The restart an exploit emits, or `None` for a fork (see
    /// [`with_restart`](Pbt::with_restart)).
    #[must_use]
    pub const fn restart(&self) -> Option<RestartMode> {
        self.restart
    }

    /// Checks configuration at the fallible scheduler boundary.
    ///
    /// The public builders stay infallible for compatibility: finite fractions
    /// are clamped, while non-finite values are retained and rejected when a
    /// report would use this scheduler. Zero fractions are valid and disable
    /// the corresponding exploit quantile.
    fn validate(&self) -> Result<()> {
        if self.interval == 0 {
            return Err(Error::InvalidSpace(
                "a PBT interval must be at least 1".into(),
            ));
        }
        if self.horizon == Some(0) {
            return Err(Error::InvalidSpace(
                "a PBT horizon must be at least 1: step 0 is the start line, not a final report"
                    .into(),
            ));
        }
        if !self.bottom_fraction.is_finite() || !(0.0..=1.0).contains(&self.bottom_fraction) {
            return Err(Error::InvalidSpace(format!(
                "PBT bottom fraction must be finite and in [0, 1], got {}",
                self.bottom_fraction
            )));
        }
        if !self.top_fraction.is_finite() || !(0.0..=1.0).contains(&self.top_fraction) {
            return Err(Error::InvalidSpace(format!(
                "PBT top fraction must be finite and in [0, 1], got {}",
                self.top_fraction
            )));
        }
        if let Some(mode) = &self.restart {
            mode.validate()?;
        }
        self.perturb.validate()
    }

    /// The interval, in the study's resource unit, at which PBT decides.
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

    /// The value a report is ranked by, after validating the configuration and
    /// the selected objective; `None` when the report carries no value for it.
    fn ranked_value(&self, study: &StudyView, values: &[f64]) -> Result<Option<f64>> {
        self.validate()?;
        if self.obj >= study.directions().len() {
            return Err(Error::InvalidSpace(format!(
                "PBT objective index {} is outside the study's {} objective(s)",
                self.obj,
                study.directions().len()
            )));
        }
        Ok(values.get(self.obj).copied())
    }

    /// The exploit-and-explore decision for `value` reported at `step` by
    /// `reporter`.
    ///
    /// Split out of [`on_report`](Scheduler::on_report) so it is testable without
    /// the loop. Returns [`Continue`](Decision::Continue) unless the reporter is
    /// an interval-boundary underperformer with a top performer to copy, in which
    /// case it returns a [`Fork`](Decision::Fork) of that top performer with the
    /// explore mutation applied (a [`Restart`](Decision::Restart) when one is
    /// configured).
    ///
    /// `cache` holds the population at `step`. A single report passes an empty
    /// cell; a batch shares one cell across its reports, which all use one step
    /// and one view, so the population is gathered once per batch.
    fn decide<'v>(
        &self,
        view: &'v StudyView,
        reporter: &TrialMeta,
        step: u64,
        value: f64,
        cache: &OnceCell<Population<'v>>,
    ) -> Result<Decision> {
        let [direction] = view.directions() else {
            // Successive-halving-style single-objective ranking; a multi-objective
            // study is never forked rather than gate on one dimension.
            return Ok(Decision::Continue);
        };
        let direction = *direction;

        if !is_interval_boundary(step, self.interval) {
            return Ok(Decision::Continue);
        }
        // A terminal report is recorded by the study loop and ranked by the
        // members that report after it; it never forks.
        if self.horizon.is_some_and(|horizon| step >= horizon) {
            return Ok(Decision::Continue);
        }

        // The population that reached this interval: every occupant with a value
        // at exactly this step. The reporting trial is normally not in the view
        // (created after the ask-time sync); it is excluded explicitly anyway —
        // so it can never rank against or exploit *itself* — and ranked in
        // separately below.
        let population = cache.get_or_init(|| Population::gather(view, step, self.obj));
        let reporter_at = population
            .occupants
            .iter()
            .position(|(trial, _)| trial.id == reporter.id);
        let members: Vec<(&FrozenTrial, f64)> = population
            .occupants
            .iter()
            .filter(|(trial, _)| trial.id != reporter.id)
            .copied()
            .collect();

        let n = members.len() + 1; // + the reporter
        let n_bottom = quantile_count(self.bottom_fraction, n);
        let n_top = quantile_count(self.top_fraction, n);
        if !quantiles_have_candidates(n_bottom, n_top) {
            // Population too small for a quantile to name anyone — optimistic, so
            // a baseline can form (the degenerate one-trial case lands here too).
            return Ok(Decision::Continue);
        }

        if !reporter_is_underperformer(
            direction,
            &members,
            value,
            self.ties,
            n_bottom,
            reporter.sampler_seed,
            step,
        ) {
            return Ok(Decision::Continue);
        }

        // The top set: the best `n_top` members (fewer than `n_top` peers are
        // strictly better), excluding diverged ones — a NaN top performer has no
        // meaningful checkpoint to copy. A member's peers are the occupants
        // without the reporter, so its count is the population's count less
        // one when the excluded reporter is among those better than it.
        let better = population.better(direction);
        let reporter_value = reporter_at.map(|at| population.occupants[at].1);
        let top = top_performers(
            population,
            better,
            reporter_at,
            reporter_value,
            direction,
            n_top,
        );
        if top.is_empty() {
            // No top performer to exploit (e.g. everyone else diverged) — clean,
            // not a panic.
            return Ok(Decision::Continue);
        }

        // Exploit: choose a top performer, and explore: perturb it. Both draw
        // from an RNG seeded from the reporting trial's derived seed and the step,
        // so the choice is reproducible single-worker and never uses ambient
        // entropy (`docs/concepts/determinism.md`).
        let mut rng = seed::rng_from_seed(seed::seed_for(
            reporter.sampler_seed,
            step,
            Stream::Scheduler,
        ));
        let parent = top[rng.random_range(0..top.len())];
        let mutation = self.perturb.mutate(parent, &self.frozen, &mut rng)?;
        Ok(match self.restart {
            Some(mode) => Decision::Restart {
                parent: parent.id,
                mutation,
                mode,
            },
            None => Decision::Fork {
                parent: parent.id,
                mutation,
            },
        })
    }
}

/// Checks whether a report is at a nonzero interval boundary.
fn is_interval_boundary(step: u64, interval: u64) -> bool {
    // Only an exact interval boundary is a decision point (step 0 is the
    // start line, never a boundary), so the ranked value is the value *at
    // that resource*, the same resource every competitor is judged at —
    // exactly ASHA's rung discipline.
    step != 0 && step.is_multiple_of(interval)
}

fn quantiles_have_candidates(n_bottom: usize, n_top: usize) -> bool {
    n_bottom != 0 && n_top != 0
}

/// Checks whether the reporter falls in the population's bottom quantile.
///
/// The reporter underperforms when at least `n - n_bottom` members rank
/// above it — i.e. it is among the worst `n_bottom`. Under `TieBreak::Strict` ties never count as "better", so a trial tied with
/// the field is never an underperformer; `TieBreak::Seeded` places the reporter
/// uniformly inside its tie group. A NaN (diverged) reporter is always an
/// underperformer.
fn reporter_is_underperformer(
    direction: Direction,
    members: &[(&FrozenTrial, f64)],
    value: f64,
    ties: TieBreak,
    n_bottom: usize,
    sampler_seed: u64,
    step: u64,
) -> bool {
    // The reporter underperforms when at least `n - n_bottom` members rank
    // above it — i.e. it is among the worst `n_bottom`. Under
    // `TieBreak::Strict` ties never count as "better", so a trial tied with
    // the field is never an underperformer; `TieBreak::Seeded` places the
    // reporter uniformly inside its tie group. A NaN (diverged) reporter is
    // always an underperformer.
    let strictly_better = members
        .iter()
        .filter(|(_, other)| direction.is_better(*other, value))
        .count();
    let tied_above = match ties {
        TieBreak::Strict => 0,
        TieBreak::Seeded => {
            // Tied: neither ranks above the other, and both are numbers.
            let tie_count = members
                .iter()
                .filter(|(_, other)| {
                    !other.is_nan()
                        && !direction.is_better(*other, value)
                        && !direction.is_better(value, *other)
                })
                .count();
            if tie_count == 0 {
                0
            } else {
                let decision_seed = seed::seed_for(sampler_seed, step, Stream::Scheduler);
                let mut draw =
                    seed::rng_from_seed(seed::seed_for(decision_seed, 1, Stream::Scheduler));
                draw.random_range(0..=tie_count)
            }
        }
    };
    value.is_nan() || strictly_better + tied_above >= members.len() + 1 - n_bottom
}

fn top_performers<'a>(
    population: &'a Population<'_>,
    better: &[usize],
    reporter_at: Option<usize>,
    reporter_value: Option<f64>,
    direction: Direction,
    n_top: usize,
) -> Vec<&'a FrozenTrial> {
    population
        .occupants
        .iter()
        .zip(better.iter().copied())
        .enumerate()
        .filter(|&(at, _)| Some(at) != reporter_at)
        .filter(|(_, ((_, value), _))| !value.is_nan())
        .filter(|(_, ((_, value), above))| {
            let reporter_above =
                reporter_value.is_some_and(|reporter| direction.is_better(reporter, *value));
            *above - usize::from(reporter_above) < n_top
        })
        .map(|(_, ((trial, _), _))| *trial)
        .collect()
}

impl Scheduler for Pbt {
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
        let view = super::population::population_view(study, reports)?;
        // `population_view` checked that every report uses one step, so one
        // population serves the whole batch; each report only excludes itself.
        let cache = OnceCell::new();
        reports
            .iter()
            .map(|report| {
                let decision = match self.ranked_value(&view, &report.values)? {
                    Some(value) => self.decide(&view, &report.trial, report.step, value, &cache)?,
                    None => Decision::Continue,
                };
                Ok(PopulationDecision {
                    trial: report.trial.id,
                    decision,
                })
            })
            .collect()
    }

    /// Exploits-and-explores at each interval; see the [type docs](Pbt).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a
    /// configuration knob or selected objective is invalid, or if an explored
    /// scalar cannot represent its requested perturbation.
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        let Some(value) = self.ranked_value(study, values)? else {
            return Ok(Decision::Continue);
        };
        self.decide(study, trial, step, value, &OnceCell::new())
    }

    /// `None`: PBT's genealogy lives in storage (parent links + checkpoints), so
    /// the scheduler recomputes every decision from the [`StudyView`] and persists
    /// nothing — see [the type docs](Pbt#determinism).
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }
}

/// The population at one decision step: every occupant with a value at that
/// step, in view order, with each occupant's count of strictly better
/// occupants computed on first use.
#[derive(Debug)]
struct Population<'view> {
    /// The occupants and their values at the step.
    occupants: Vec<(&'view FrozenTrial, f64)>,
    /// Per occupant, how many occupants are strictly better.
    better: OnceCell<Vec<usize>>,
}

impl<'view> Population<'view> {
    /// The occupants of `view` with a value for objective `obj` at `step`.
    fn gather(view: &'view StudyView, step: u64, obj: usize) -> Self {
        Self {
            occupants: view
                .all()
                .filter(|trial| rung::occupies_population(trial.state))
                .filter_map(|trial| rung::value_at_step(trial, step, obj).map(|v| (trial, v)))
                .collect(),
            better: OnceCell::new(),
        }
    }

    /// Per occupant, the number of occupants strictly better than it under
    /// `direction`, which is fixed per study, so the first call settles it.
    fn better(&self, direction: Direction) -> &[usize] {
        self.better.get_or_init(|| {
            self.occupants
                .iter()
                .map(|(_, v)| {
                    self.occupants
                        .iter()
                        .filter(|(_, other)| direction.is_better(*other, *v))
                        .count()
                })
                .collect()
        })
    }
}

/// `floor(fraction · n)` for a quantile over a population of `n`.
///
/// `fraction` is clamped to `[0, 1]`, so the product lies in `[0, n]`: it is
/// non-negative and never exceeds `n`, so the floored cast to `usize` is total.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a population count is tiny (exact in f64); the product lies in [0, n], so the floored cast is non-negative and within usize"
)]
pub fn quantile_count(fraction: f64, n: usize) -> usize {
    (fraction.clamp(0.0, 1.0) * n as f64).floor() as usize
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "tests compare exact constants and cast small counts"
)]
mod tests {
    use super::{
        DEFAULT_PERTURB_DOWN, DEFAULT_PERTURB_UP, I64_MAX_EXCLUSIVE_F64, I64_MIN_F64, Pbt, Perturb,
        TieBreak,
    };
    use crate::direction::Direction;
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::{
        Decision, PopulationReport, PopulationReportMode, RestartMode, Scheduler,
    };
    use crate::seed::{self, Stream};
    use crate::space::{Distribution, ParamValue};
    use crate::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState};
    use crate::view::StudyView;
    use rand::RngExt;
    use std::collections::BTreeSet;

    const STUDY: StudyId = StudyId::new(1);

    /// The shortened `scale_int` bounds keep the exact bits of the former
    /// literals `-9_223_372_036_854_775_808.0` and `9_223_372_036_854_775_808.0`.
    #[test]
    fn scale_int_bounds_keep_their_exact_bits() {
        assert_eq!(I64_MIN_F64.to_bits(), 0xc3e0_0000_0000_0000);
        assert_eq!(I64_MAX_EXCLUSIVE_F64.to_bits(), 0x43e0_0000_0000_0000);
        assert_eq!(I64_MAX_EXCLUSIVE_F64, 2_f64.powi(63));
        assert_eq!(I64_MIN_F64, i64::MIN as f64);
    }

    /// A completed population member: `value` at the interval `step`, carrying a
    /// scalar `lr` (and its recorded distribution, so a perturbation can clamp).
    fn member(number: u64, step: u64, value: f64, lr: f64) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(100 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Complete;
        trial.intermediates = vec![Intermediate {
            step,
            values: vec![value],
        }];
        trial.params.insert("lr", ParamValue::F64(lr));
        trial.distributions.insert(
            "lr".into(),
            Distribution::try_new_with_float(1e-4, 1.0).unwrap(),
        );
        trial
    }

    fn view(direction: Direction) -> StudyView {
        StudyView::new(STUDY, vec![direction], None)
    }

    /// The reporting trial, with a fixed derived seed so the exploit choice is
    /// reproducible.
    fn reporter(number: u64) -> TrialMeta {
        TrialMeta::new_with_study_seed(TrialId::new(9), TrialNumber::new(number), 42)
    }

    /// A hand-built population of five members with values `10..50` at the
    /// interval, each with a distinct `lr`.
    fn population(direction: Direction) -> StudyView {
        let mut v = view(direction);
        for (n, (value, lr)) in [
            (10.0, 0.10),
            (20.0, 0.20),
            (30.0, 0.30),
            (40.0, 0.40),
            (50.0, 0.50),
        ]
        .into_iter()
        .enumerate()
        {
            v.upsert(member(n as u64, 10, value, lr));
        }
        v
    }

    // ---- the exploit / continue decision -----------------------------------

    /// An underperformer at the interval forks from a top performer, carrying a
    /// scalar-only mutation; the parent it copies is one of the top set.
    #[test]
    fn an_underperformer_forks_from_a_top_performer() {
        let pbt = Pbt::try_new(10).unwrap();
        let v = population(Direction::Minimize); // best = small
        // Reporter value 99 (worst of six): n = 6, n_bottom = 1, n_top = 1.
        let decision = pbt.on_report(&v, &reporter(5), 10, &[99.0]).unwrap();
        let Decision::Fork { parent, mutation } = decision else {
            panic!("an interval-boundary underperformer must fork, got {decision:?}");
        };
        // The exploited parent is the best member (value 10, number 0) — the only
        // one in the top 1/6.
        assert_eq!(parent, TrialId::new(100), "copies the single top performer");
        // The mutation perturbs the parent's scalar `lr` and nothing else.
        assert_eq!(mutation.len(), 1);
        let perturbed = mutation.get("lr").unwrap().as_f64().unwrap();
        // Parent lr is 0.10; the factor is 0.8 or 1.2.
        assert!(
            perturbed == 0.10 * DEFAULT_PERTURB_DOWN || perturbed == 0.10 * DEFAULT_PERTURB_UP,
            "explore multiplies the scalar by one of the two factors, got {perturbed}"
        );
    }

    #[test]
    fn batched_synthetic_population_returns_one_exploit_explore_command() {
        let scheduler = Pbt::try_new(10).unwrap();
        let mut study = view(Direction::Minimize);
        let values = [10.0, 20.0, 30.0, 40.0, 99.0];
        let reports: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(number, value)| {
                let mut trial = member(number as u64, 10, *value, 0.1 * (number as f64 + 1.0));
                trial.state = TrialState::Running;
                let meta = trial.meta(42);
                study.upsert(trial);
                PopulationReport::new(meta, 10, vec![*value])
            })
            .collect();
        let original = study.clone();

        assert_eq!(
            scheduler.population_report_mode(),
            PopulationReportMode::Batched
        );
        let decisions = scheduler.on_population_report(&study, &reports).unwrap();
        assert_eq!(decisions.len(), 5);
        for (index, decision) in decisions.iter().enumerate() {
            assert_eq!(decision.trial, reports[index].trial.id);
            if index == 4 {
                let Decision::Fork { parent, mutation } = &decision.decision else {
                    panic!("the synthetic bottom member must exploit and explore");
                };
                assert_eq!(*parent, reports[0].trial.id);
                let lr = mutation.get("lr").and_then(ParamValue::as_f64).unwrap();
                assert!(
                    (lr - 0.08).abs() < 1e-14 || (lr - 0.12).abs() < 1e-14,
                    "explore mutation is {lr}"
                );
            } else {
                assert_eq!(decision.decision, Decision::Continue);
            }
        }
        assert_eq!(study, original, "input snapshot stays untouched");
    }

    /// A configured restart keeps the seeded exploit choice: the same donor and
    /// mutation as the default fork, carried by a `Restart` in the chosen mode.
    #[test]
    fn a_configured_restart_replaces_the_fork_with_the_same_choice() {
        let v = population(Direction::Minimize);
        let Decision::Fork { parent, mutation } = Pbt::try_new(10)
            .unwrap()
            .on_report(&v, &reporter(5), 10, &[99.0])
            .unwrap()
        else {
            panic!("the default exploit is a fork");
        };
        for mode in [
            RestartMode::Fresh,
            RestartMode::try_new_with_shrink_perturb(0.5, 0.01).unwrap(),
        ] {
            let pbt = Pbt::try_new(10).unwrap().with_restart(mode);
            assert_eq!(pbt.restart(), Some(mode));
            assert_eq!(
                pbt.on_report(&v, &reporter(5), 10, &[99.0]).unwrap(),
                Decision::Restart {
                    parent,
                    mutation: mutation.clone(),
                    mode,
                }
            );
        }
        assert_eq!(Pbt::try_new(10).unwrap().restart(), None);
    }

    /// An invalid restart mode is rejected when a report uses the scheduler.
    #[test]
    fn an_invalid_restart_mode_is_rejected_at_report() {
        let v = population(Direction::Minimize);
        let pbt = Pbt::try_new(10)
            .unwrap()
            .with_restart(RestartMode::ShrinkPerturb {
                shrink: 0.0,
                noise: 0.1,
            });
        assert!(matches!(
            pbt.on_report(&v, &reporter(5), 10, &[99.0]),
            Err(Error::Scheduler(_))
        ));
    }

    /// A trial above the exploit quantile just continues.
    #[test]
    fn a_top_performer_continues() {
        let pbt = Pbt::try_new(10).unwrap();
        let v = population(Direction::Minimize);
        // Reporter value 5 (best of six): not in the worst 1/6.
        assert_eq!(
            pbt.on_report(&v, &reporter(5), 10, &[5.0]).unwrap(),
            Decision::Continue
        );
    }

    /// Maximize flips which end exploits.
    #[test]
    fn maximize_flips_who_exploits() {
        let pbt = Pbt::try_new(10).unwrap();
        let v = population(Direction::Maximize); // best = large
        // Worst of six (value 5) exploits; it copies the best (value 50).
        let decision = pbt.on_report(&v, &reporter(5), 10, &[5.0]).unwrap();
        let Decision::Fork { parent, .. } = decision else {
            panic!("got {decision:?}");
        };
        assert_eq!(parent, TrialId::new(104), "copies the highest-value member");
        // The best of six just continues.
        assert_eq!(
            pbt.on_report(&v, &reporter(5), 10, &[55.0]).unwrap(),
            Decision::Continue
        );
    }

    /// Between intervals nothing is ever a decision point, so no fork fires even
    /// for the worst trial.
    #[test]
    fn between_intervals_is_never_a_decision_point() {
        let pbt = Pbt::try_new(10).unwrap();
        let v = population(Direction::Minimize); // members reported at step 10
        for step in [1, 5, 9, 11, 15, 19] {
            assert_eq!(
                pbt.on_report(&v, &reporter(5), step, &[999.0]).unwrap(),
                Decision::Continue,
                "step {step} is not an interval boundary"
            );
        }
        // The interval boundary (step 10, where the population reported) fires.
        assert!(matches!(
            pbt.on_report(&v, &reporter(5), 10, &[999.0]).unwrap(),
            Decision::Fork { .. }
        ));
    }

    /// A diverged (NaN) reporter is always an underperformer and exploits — the
    /// RL crash-reality case.
    #[test]
    fn a_diverged_reporter_exploits() {
        let pbt = Pbt::try_new(10).unwrap();
        let v = population(Direction::Minimize);
        assert!(matches!(
            pbt.on_report(&v, &reporter(5), 10, &[f64::NAN]).unwrap(),
            Decision::Fork { .. }
        ));
    }

    // ---- the perturbation math ---------------------------------------------

    /// The perturbation multiplies scalars by a factor, clamps to bounds, and
    /// never touches shape (categorical/boolean) parameters.
    /// A stepped scalar lands on its grid after the explore step. Before the
    /// snap, `1.0 * 1.2` clamped to `5.0` and `5.0 * 0.8 = 4.0` stayed off a
    /// grid of step 1.5, and the fork child's first suggest refused it.
    #[test]
    fn perturbation_keeps_stepped_scalars_on_their_grid() {
        use rand::SeedableRng;
        let float = Distribution::try_new_with_stepped_float(-1.0, 5.0, 1.5).unwrap();
        let int = Distribution::try_new_with_stepped_int(0, 20, 4).unwrap();
        for seed in 0..32 {
            for (x, n) in [(2.0, 8), (5.0, 20), (-1.0, 4)] {
                let mut parent = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
                parent.params.insert("x", ParamValue::F64(x));
                parent.distributions.insert("x".into(), float.clone());
                parent.params.insert("n", ParamValue::I64(n));
                parent.distributions.insert("n".into(), int.clone());
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mutation = Perturb::default()
                    .mutate(&parent, &BTreeSet::new(), &mut rng)
                    .unwrap();
                let x = mutation.get("x").unwrap();
                let n = mutation.get("n").unwrap();
                assert!(
                    float.contains(x),
                    "seed {seed}: {x:?} is off the float grid"
                );
                assert!(int.contains(n), "seed {seed}: {n:?} is off the int grid");
            }
        }
        // An unstepped scalar keeps its exact scaled value.
        let mut parent = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        parent.params.insert("lr", ParamValue::F64(0.3));
        parent.distributions.insert(
            "lr".into(),
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        );
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let lr = Perturb::default()
            .mutate(&parent, &BTreeSet::new(), &mut rng)
            .unwrap()
            .get("lr")
            .and_then(ParamValue::as_f64)
            .unwrap();
        assert!(lr == 0.3 * 0.8 || lr == 0.3 * 1.2, "{lr}");
    }

    #[test]
    fn perturbation_scales_scalars_clamps_and_skips_shape() {
        use rand::SeedableRng;
        let mut parent = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        parent.params.insert("lr", ParamValue::F64(0.5));
        parent.distributions.insert(
            "lr".into(),
            Distribution::try_new_with_float(1e-4, 1.0).unwrap(),
        );
        parent.params.insert("epochs", ParamValue::I64(10));
        parent.distributions.insert(
            "epochs".into(),
            Distribution::try_new_with_int(1, 100).unwrap(),
        );
        // A scalar at the upper bound: even the up-factor must clamp back in.
        parent.params.insert("clip", ParamValue::F64(1.0));
        parent.distributions.insert(
            "clip".into(),
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        );
        // Shape parameters must be left out of the mutation entirely.
        parent.params.insert("opt", ParamValue::Cat(1));
        parent.params.insert("use_gae", ParamValue::Bool(true));

        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mutation = Perturb::default()
            .mutate(&parent, &BTreeSet::new(), &mut rng)
            .unwrap();

        // Only the three scalars are perturbed; the two shape params are absent.
        assert_eq!(mutation.len(), 3, "shape parameters are not perturbed");
        assert!(mutation.get("opt").is_none());
        assert!(mutation.get("use_gae").is_none());

        let lr = mutation.get("lr").unwrap().as_f64().unwrap();
        assert!(
            lr == 0.5 * 0.8 || lr == 0.5 * 1.2,
            "lr scaled by a factor: {lr}"
        );

        let epochs = mutation.get("epochs").unwrap().as_i64().unwrap();
        assert!(
            epochs == 8 || epochs == 12,
            "epochs scaled and rounded: {epochs}"
        );

        let clip = mutation.get("clip").unwrap().as_f64().unwrap();
        assert!(
            clip <= 1.0,
            "a perturbed scalar is clamped to its bounds: {clip}"
        );
        assert!(
            clip == 1.0 * 0.8 || clip == 1.0,
            "0.8 stays in-range, 1.2 clamps to 1.0"
        );
    }

    #[test]
    fn an_unrepresentable_perturbation_is_an_explicit_error() {
        use rand::{RngExt, SeedableRng};

        let mut parent = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        parent.params.insert("lr", ParamValue::F64(f64::MAX));

        // Keep the factor draw identical to ordinary mutation, while selecting
        // the upward factor that overflows this deliberately extreme value.
        let seed = (0_u64..1_000)
            .find(|&seed| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.random::<bool>()
            })
            .expect("a seed with an upward first draw");
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let result =
            Perturb::new_with_factors(0.8, 2.0).mutate(&parent, &BTreeSet::new(), &mut rng);
        let _ = result.expect_err("overflow must not silently omit the scalar");

        let mut integer_parent = FrozenTrial::new(TrialId::new(2), TrialNumber::new(1), STUDY, 0);
        integer_parent
            .params
            .insert("steps", ParamValue::I64(i64::MAX));
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let _ = Perturb::new_with_factors(0.8, 2.0)
            .mutate(&integer_parent, &BTreeSet::new(), &mut rng)
            .expect_err("integer overflow must not silently saturate the scalar");
    }

    /// A **scalar** shape parameter — the case the `Cat`/`Bool` skip rule cannot
    /// see — is perturbed by default and left alone once frozen.
    ///
    /// This is the `sac.hidden` trap: an integer network width is a shape
    /// parameter, the loop's scalar-only fork guard accepts its mutation, and the
    /// resume then fails with `checkpoint load incomplete`
    /// The first half of the test is the bug,
    /// the second half is the fix.
    #[test]
    fn a_frozen_scalar_shape_parameter_is_not_perturbed() {
        use rand::SeedableRng;
        let mut parent = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        parent.params.insert("lr", ParamValue::F64(0.5));
        parent.distributions.insert(
            "lr".into(),
            Distribution::try_new_with_float(1e-4, 1.0).unwrap(),
        );
        parent.params.insert("sac.hidden", ParamValue::I64(256));
        parent.distributions.insert(
            "sac.hidden".into(),
            Distribution::try_new_with_int(64, 512).unwrap(),
        );

        // Unfrozen: an integer width IS perturbed — the trap.
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let unfrozen = Perturb::default()
            .mutate(&parent, &BTreeSet::new(), &mut rng)
            .unwrap();
        let hidden = unfrozen.get("sac.hidden").unwrap().as_i64().unwrap();
        assert_ne!(
            hidden, 256,
            "an Int shape parameter is perturbed by default"
        );

        // Frozen: absent from the mutation entirely, so the fork child inherits
        // the parent's width verbatim and the checkpoint still loads.
        let frozen = BTreeSet::from(["sac.hidden".to_owned()]);
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mutated = Perturb::default()
            .mutate(&parent, &frozen, &mut rng)
            .unwrap();
        assert!(mutated.get("sac.hidden").is_none());
        assert!(
            mutated.get("lr").is_some(),
            "freezing one name must not disable the others"
        );
    }

    /// Freezing a parameter skips its perturbation draw **before** the draw is
    /// taken, so a *later* parameter's value shifts to what it gets when the
    /// frozen one is genuinely skipped — not drawn-then-discarded.
    ///
    /// The determinism contract on [`Pbt::with_frozen`] says the `continue` sits
    /// *before* `perturb_one`. The only other frozen test freezes a name that
    /// sorts LAST, so moving the `continue` to after the draw would still pass it;
    /// this one freezes a name that sorts FIRST and asserts the follower's exact
    /// value, so inverting the skip (draw-then-discard) fails it.
    #[test]
    fn freezing_a_parameter_skips_its_draw_before_the_follower() {
        use rand::{RngExt, SeedableRng};
        use rand_chacha::ChaCha8Rng;
        // Two scalars; the `Assignment` iterates sorted, so `a_lr` precedes `z_lr`.
        let mut parent = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        for name in ["a_lr", "z_lr"] {
            parent.params.insert(name, ParamValue::F64(0.5));
            parent.distributions.insert(
                name.into(),
                Distribution::try_new_with_float(1e-4, 1.0).unwrap(),
            );
        }

        // A seed whose first two `bool` draws DIFFER, so skipping vs
        // drawing-then-discarding the frozen parameter genuinely changes the
        // follower's factor — without that, the test could not discriminate.
        let seed = (0_u64..1_000)
            .find(|&s| {
                let mut r = ChaCha8Rng::seed_from_u64(s);
                let first: bool = r.random();
                let second: bool = r.random();
                first != second
            })
            .expect("some seed in 0..1000 has two differing initial bool draws");

        // With `a_lr` frozen, `z_lr` is the FIRST parameter to draw, so it takes
        // the first bool. (Drawn-then-discarded, it would take the second.)
        let mut reference = ChaCha8Rng::seed_from_u64(seed);
        let z_factor = if reference.random::<bool>() {
            DEFAULT_PERTURB_UP
        } else {
            DEFAULT_PERTURB_DOWN
        };
        let expected = 0.5 * z_factor;

        let frozen = BTreeSet::from(["a_lr".to_owned()]);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mutation = Perturb::default()
            .mutate(&parent, &frozen, &mut rng)
            .unwrap();

        assert!(mutation.get("a_lr").is_none(), "the frozen name is skipped");
        assert_eq!(
            mutation.get("z_lr").unwrap().as_f64().unwrap(),
            expected,
            "the follower uses the factor from the FIRST draw (frozen skipped before its \
             draw), not the second (drawn-then-discarded)"
        );
    }

    /// The builder accumulates names, exposes them sorted, and reaches the real
    /// decision path.
    #[test]
    fn the_frozen_list_accumulates_and_reaches_the_decision() {
        let pbt = Pbt::try_new(10)
            .unwrap()
            .with_frozen(["sac.hidden"])
            .with_frozen(["ppo.hidden".to_owned()]);
        assert_eq!(
            pbt.frozen().collect::<Vec<_>>(),
            ["ppo.hidden", "sac.hidden"],
            "names accumulate and are exposed in sorted order"
        );
        assert!(Pbt::try_new(10).unwrap().frozen().next().is_none());

        // Through `on_report`: the population carries a scalar `lr`, and the
        // frozen scheduler must leave it out of the exploit mutation.
        let v = population(Direction::Minimize);
        let Decision::Fork { mutation, .. } = Pbt::try_new(10)
            .unwrap()
            .with_frozen(["lr"])
            .on_report(&v, &reporter(5), 10, &[99.0])
            .unwrap()
        else {
            panic!("an underperformer must still fork");
        };
        assert!(
            mutation.get("lr").is_none(),
            "the frozen scalar must not be perturbed by the real decision path"
        );
    }

    /// The fork mutation is scalar-only, so the loop's scalar-only fork guard
    /// always accepts it.
    #[test]
    fn the_fork_mutation_is_scalar_only() {
        let pbt = Pbt::try_new(10).unwrap();
        let mut v = view(Direction::Minimize);
        // A population whose members carry a shape parameter too.
        for (n, value) in [10.0, 20.0, 30.0, 40.0, 50.0].into_iter().enumerate() {
            let mut m = member(n as u64, 10, value, 0.1 * (n as f64 + 1.0));
            m.params.insert("opt", ParamValue::Cat(0));
            v.upsert(m);
        }
        let Decision::Fork { mutation, .. } = pbt.on_report(&v, &reporter(5), 10, &[99.0]).unwrap()
        else {
            panic!("expected a fork");
        };
        for (name, value) in &mutation {
            assert!(
                matches!(value, ParamValue::F64(_) | ParamValue::I64(_)),
                "mutation of `{name}` must be scalar, got {value:?}"
            );
        }
    }

    // ---- determinism -------------------------------------------------------

    /// The same view, reporter and step decide identically (parent *and*
    /// perturbation) — single-worker reproducibility.
    #[test]
    fn the_decision_is_deterministic() {
        let pbt = Pbt::try_new(10).unwrap();
        let v = population(Direction::Minimize);
        let first = pbt.on_report(&v, &reporter(5), 10, &[99.0]).unwrap();
        let second = pbt.on_report(&v, &reporter(5), 10, &[99.0]).unwrap();
        assert_eq!(first, second, "same inputs, same fork parent and mutation");
        // A different reporting trial number seeds a (possibly) different choice,
        // but is itself reproducible.
        let other = pbt.on_report(&v, &reporter(6), 10, &[99.0]).unwrap();
        assert_eq!(other, pbt.on_report(&v, &reporter(6), 10, &[99.0]).unwrap());
    }

    // ---- degenerate cases (clean, never a panic) ---------------------------

    /// A population too small for a quantile (one trial, all-equal, no top) just
    /// continues.
    #[test]
    fn degenerate_populations_continue_cleanly() {
        let pbt = Pbt::try_new(10).unwrap();

        // One trial (the reporter alone): n = 1, no quantile, Continue.
        let empty = view(Direction::Minimize);
        assert_eq!(
            pbt.on_report(&empty, &reporter(0), 10, &[5.0]).unwrap(),
            Decision::Continue
        );

        // All-equal values across a full population: nobody is *strictly* worse,
        // so nobody exploits.
        let mut equal = view(Direction::Minimize);
        for n in 0..5 {
            equal.upsert(member(n, 10, 7.0, 0.1));
        }
        assert_eq!(
            pbt.on_report(&equal, &reporter(5), 10, &[7.0]).unwrap(),
            Decision::Continue,
            "an all-equal field prunes nobody"
        );

        // No usable top performer: every member diverged (NaN), so even a NaN
        // reporter has nothing to copy.
        let mut all_nan = view(Direction::Minimize);
        for n in 0..5 {
            all_nan.upsert(member(n, 10, f64::NAN, 0.1));
        }
        assert_eq!(
            pbt.on_report(&all_nan, &reporter(5), 10, &[f64::NAN])
                .unwrap(),
            Decision::Continue,
            "no finite top performer to exploit"
        );
    }

    /// A multi-objective study is never forked (no single dimension to rank by).
    #[test]
    fn multi_objective_is_never_forked() {
        let pbt = Pbt::try_new(10).unwrap();
        let mut v = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
        for n in 0..5 {
            let mut m = member(n, 10, 9.0, 0.1);
            m.intermediates = vec![Intermediate {
                step: 10,
                values: vec![9.0, 9.0],
            }];
            v.upsert(m);
        }
        assert_eq!(
            pbt.on_report(&v, &reporter(5), 10, &[100.0, 100.0])
                .unwrap(),
            Decision::Continue
        );
    }

    #[test]
    fn a_zero_interval_is_rejected() {
        let _ = Pbt::try_new(0).expect_err("an interval of 0 gates before any run");
        Pbt::try_new(1).expect("an interval of 1 is valid");
    }

    /// `quantile_count` is `floor(clamp(fraction, 0, 1) · n)`.
    #[test]
    fn quantile_count_floors_the_clamped_fraction_of_n() {
        for (fraction, n, count) in [
            (0.2, 10, 2),
            (0.2, 9, 1),
            (0.25, 3, 0),
            (0.5, 5, 2),
            (1.0, 7, 7),
            (2.0, 7, 7),
            (-1.0, 7, 0),
            (0.0, 7, 0),
            (0.999, 0, 0),
        ] {
            assert_eq!(
                super::quantile_count(fraction, n),
                count,
                "{fraction} of {n}"
            );
        }
    }

    #[test]
    fn fractions_are_clamped_and_no_state_is_persisted() {
        let pbt = Pbt::try_new(5)
            .unwrap()
            .with_bottom_fraction(2.0)
            .with_top_fraction(-1.0);
        assert_eq!(pbt.bottom_fraction(), 1.0);
        assert_eq!(pbt.top_fraction(), 0.0);
        assert!(
            pbt.state().unwrap().is_none(),
            "PBT recomputes from the view"
        );
    }

    #[test]
    fn invalid_pbt_configuration_is_rejected_at_report() {
        let view = view(Direction::Minimize);
        for pbt in [
            Pbt::try_new(5).unwrap().with_bottom_fraction(f64::NAN),
            Pbt::try_new(5).unwrap().with_top_fraction(f64::INFINITY),
            Pbt::try_new(5)
                .unwrap()
                .with_perturb(Perturb::new_with_factors(0.0, 1.2)),
            Pbt::try_new(5)
                .unwrap()
                .with_perturb(Perturb::new_with_factors(0.8, 1.0)),
            Pbt::try_new(5)
                .unwrap()
                .with_perturb(Perturb::new_with_factors(0.8, f64::NAN)),
            Pbt::try_new(5).unwrap().with_objective(1),
        ] {
            let _ = pbt
                .on_report(&view, &reporter(0), 5, &[0.5])
                .expect_err("invalid report must be rejected");
        }

        // Finite out-of-range fractions retain the documented clamping behavior.
        assert_eq!(
            Pbt::try_new(5)
                .unwrap()
                .with_bottom_fraction(2.0)
                .bottom_fraction(),
            1.0
        );
        assert_eq!(
            Pbt::try_new(5)
                .unwrap()
                .with_top_fraction(-1.0)
                .top_fraction(),
            0.0
        );
    }

    // ---- end to end through the real study loop ----------------------------

    use crate::clock::ManualClock;
    use crate::error;
    use crate::objective::{Outcome, TrialCtx};
    use crate::space::{ParamSpec, Scale, SpaceSchema};
    use crate::study::{Budget, Study, StudyConfig};
    use rand_chacha::ChaCha8Rng;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    fn lr_space() -> SpaceSchema {
        SpaceSchema::try_new([ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_float(1e-3, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap()
    }

    /// One trial's e2e record: its id, its fork parent (if any) and its `lr`.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Node {
        id: TrialId,
        parent: Option<TrialId>,
        lr: f64,
    }

    /// Runs a small single-worker PBT study whose per-trial value is its trial
    /// number (so later trials are the worst of the field and provoke a fork),
    /// and returns, per trial number, its [`Node`].
    fn run_pbt(seed: u64) -> BTreeMap<u64, Node> {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(Arc::new(Pbt::try_new(1).unwrap())) // decide at every report (step 1)
            .budget(Budget::new_with_trials(9))
            .create(
                StudyConfig::new("pbt-e2e")
                    .with_seed(seed)
                    .with_space(lr_space()),
            )
            .unwrap();

        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> error::Result<Outcome> {
                let _lr = ctx.suggest_f64("lr", 1e-3..=1.0, Scale::Linear)?;
                // Record a checkpoint so exploit has a reference to copy.
                ctx.record_checkpoint(1, format!("ckpt/{}", ctx.meta().id.get()))?;
                // Value = trial number: monotone, so every trial from the fifth
                // on is the worst of the field so far and exploits a top one.
                let value = ctx.meta().number.get() as f64;
                ctx.report(1, &[value])?; // Pbt decides here
                Ok(value.into())
            })
            .unwrap();

        study
            .view()
            .unwrap()
            .all()
            .map(|t| {
                (
                    t.number.get(),
                    Node {
                        id: t.id,
                        parent: t.parent,
                        lr: t.params.get("lr").and_then(ParamValue::as_f64).unwrap(),
                    },
                )
            })
            .collect()
    }

    /// End to end through the real loop: a PBT study forks underperformers from
    /// top performers, records lineage on the child, perturbs the parent's `lr`,
    /// and is reproducible single-worker.
    #[test]
    fn pbt_forks_through_the_loop_with_perturbed_lineage() {
        let first = run_pbt(2024);
        let by_id: BTreeMap<TrialId, Node> = first.values().map(|n| (n.id, *n)).collect();

        // At least one trial was forked (records a parent).
        let forked: Vec<&Node> = first.values().filter(|n| n.parent.is_some()).collect();
        assert!(
            !forked.is_empty(),
            "over nine trials PBT must fork at least one underperformer"
        );

        // Each forked child's lr is the exploited parent's lr scaled by a factor
        // (possibly clamped to the [1e-3, 1.0] bounds).
        for child in &forked {
            let parent = by_id[&child.parent.unwrap()];
            let down = (parent.lr * DEFAULT_PERTURB_DOWN).clamp(1e-3, 1.0);
            let up = (parent.lr * DEFAULT_PERTURB_UP).clamp(1e-3, 1.0);
            assert!(
                child.lr == down || child.lr == up,
                "child lr {} must be parent lr {} perturbed (× {DEFAULT_PERTURB_DOWN} or × {DEFAULT_PERTURB_UP})",
                child.lr,
                parent.lr
            );
        }

        // Reproducible single-worker: the same seed replays the same lineage.
        let second = run_pbt(2024);
        assert_eq!(first, second, "single-worker PBT is reproducible");
    }

    // ---- batched population reports ---------------------------------------

    /// Five running members at the interval boundary, one report each, the
    /// same values as [`population`]'s completed members plus a laggard.
    fn running_batch(direction: Direction, sign: f64) -> (StudyView, Vec<PopulationReport>) {
        let mut study = view(direction);
        let reports: Vec<PopulationReport> = [10.0, 20.0, 30.0, 40.0, 99.0]
            .into_iter()
            .enumerate()
            .map(|(n, value)| {
                let mut trial = member(n as u64, 10, sign * value, 0.1 * (n as f64 + 1.0));
                trial.state = TrialState::Running;
                trial.intermediates.clear();
                let meta = trial.meta(42);
                study.upsert(trial);
                PopulationReport::new(meta, 10, vec![sign * value])
            })
            .collect();
        (study, reports)
    }

    /// Every malformed batch is refused before any decision is made.
    #[test]
    fn a_malformed_population_batch_fails_closed() {
        let pbt = Pbt::try_new(10).unwrap();
        let (study, reports) = running_batch(Direction::Minimize, 1.0);
        let refuse = |batch: &[PopulationReport], study: &StudyView| {
            pbt.on_population_report(study, batch).unwrap_err()
        };

        assert!(matches!(refuse(&[], &study), Error::Scheduler(_)), "empty");
        let mut misaligned = reports.clone();
        misaligned[1].step = 11;
        assert!(matches!(refuse(&misaligned, &study), Error::Scheduler(_)));
        let mut arity = reports.clone();
        arity[2].values.push(1.0);
        assert!(matches!(refuse(&arity, &study), Error::Scheduler(_)));
        let mut repeated = reports.clone();
        repeated[3] = repeated[0].clone();
        assert!(matches!(refuse(&repeated, &study), Error::Conflict(_)));
        let mut unknown = reports.clone();
        unknown[4].trial = TrialMeta::new(TrialId::new(999), TrialNumber::new(9), 42);
        assert!(matches!(refuse(&unknown, &study), Error::NotFound(_)));
        let mut renumbered = reports.clone();
        renumbered[4].trial.number = TrialNumber::new(7);
        assert!(matches!(refuse(&renumbered, &study), Error::Conflict(_)));
        let mut finished = study;
        let mut done = finished.all().next().unwrap().clone();
        done.state = TrialState::Complete;
        finished.upsert(done);
        assert!(matches!(refuse(&reports, &finished), Error::Conflict(_)));
    }

    /// `Minimize` on `v` and `Maximize` on `-v` decide every member identically.
    #[test]
    fn population_decisions_are_sign_invariant() {
        let pbt = Pbt::try_new(10).unwrap();
        let (min_study, min_reports) = running_batch(Direction::Minimize, 1.0);
        let (max_study, max_reports) = running_batch(Direction::Maximize, -1.0);
        assert_eq!(
            pbt.on_population_report(&min_study, &min_reports).unwrap(),
            pbt.on_population_report(&max_study, &max_reports).unwrap()
        );
    }

    /// A batch gathers its population once; every decision still equals the
    /// one a lone report gets from the merged view, with ties, a diverged
    /// member and completed occupants, under both tie breaks.
    #[test]
    fn batched_decisions_equal_the_per_report_path() {
        for ties in [TieBreak::Strict, TieBreak::Seeded] {
            let pbt = Pbt::try_new(10).unwrap().with_tie_break(ties);
            let mut study = view(Direction::Minimize);
            for (n, value) in [15.0, 30.0, 30.0, 60.0].into_iter().enumerate() {
                study.upsert(member(20 + n as u64, 10, value, 0.5));
            }
            let reports: Vec<PopulationReport> = [10.0, 30.0, 30.0, 45.0, f64::NAN, 99.0, 99.0]
                .into_iter()
                .enumerate()
                .map(|(n, value)| {
                    let mut trial = member(n as u64, 10, value, 0.1 * (n as f64 + 1.0));
                    trial.state = TrialState::Running;
                    trial.intermediates.clear();
                    let meta = trial.meta(42);
                    study.upsert(trial);
                    PopulationReport::new(meta, 10, vec![value])
                })
                .collect();
            let merged = super::super::population::population_view(&study, &reports).unwrap();
            let batched = pbt.on_population_report(&study, &reports).unwrap();
            assert_eq!(batched.len(), reports.len());
            for (report, decided) in reports.iter().zip(&batched) {
                assert_eq!(decided.trial, report.trial.id);
                assert_eq!(
                    decided.decision,
                    pbt.on_report(&merged, &report.trial, 10, &report.values)
                        .unwrap(),
                    "{ties:?}, trial {}",
                    report.trial.number
                );
            }
            assert!(
                batched
                    .iter()
                    .any(|decided| matches!(decided.decision, Decision::Fork { .. })),
                "{ties:?}: the batch forks its underperformers"
            );
        }
    }

    /// The checked-in population-report fixture is this scheduler's own output: the batch
    /// above and the decisions PBT returns for it, serialized.
    #[test]
    fn the_population_fixture_is_regenerated_from_pbt() {
        let pbt = Pbt::try_new(10).unwrap();
        let (study, reports) = running_batch(Direction::Minimize, 1.0);
        let decisions = pbt.on_population_report(&study, &reports).unwrap();
        let generated = serde_json::to_string_pretty(&serde_json::json!({
            "request": reports,
            "response": decisions,
        }))
        .unwrap()
            + "\n";
        let committed = include_str!("../../tests/fixtures/population-v1.json");
        assert!(
            generated == committed,
            "population-report fixture drifted; a compatible change pastes this into \
             crates/atune_core/tests/fixtures/population-v1.json:\n{generated}"
        );
    }

    /// Population-report terminal coverage: the same batch at a declared horizon records
    /// every member and forks none.
    #[test]
    fn the_population_terminal_fixture_is_regenerated_from_pbt() {
        let pbt = Pbt::try_new(10).unwrap().with_horizon(10);
        let (study, reports) = running_batch(Direction::Minimize, 1.0);
        let decisions = pbt.on_population_report(&study, &reports).unwrap();
        assert!(
            decisions
                .iter()
                .all(|decision| decision.decision == Decision::Continue)
        );
        let generated = serde_json::to_string_pretty(&serde_json::json!({
            "request": reports,
            "response": decisions,
        }))
        .unwrap()
            + "\n";
        let committed = include_str!("../../tests/fixtures/population-v1-terminal.json");
        assert!(
            generated == committed,
            "Population-report terminal fixture drifted; a compatible change pastes this into \
             crates/atune_core/tests/fixtures/population-v1-terminal.json:\n{generated}"
        );
    }

    /// A report at or past the declared horizon is terminal: it never forks,
    /// while an interior boundary of the same study still does.
    #[test]
    fn a_terminal_report_is_recorded_but_never_forks() {
        let v = population(Direction::Minimize);
        let worst = reporter(5);
        assert!(matches!(
            Pbt::try_new(10)
                .unwrap()
                .on_report(&v, &worst, 10, &[99.0])
                .unwrap(),
            Decision::Fork { .. }
        ));
        let terminal = Pbt::try_new(10).unwrap().with_horizon(10);
        assert_eq!(terminal.horizon(), Some(10));
        assert_eq!(
            terminal.on_report(&v, &worst, 10, &[99.0]).unwrap(),
            Decision::Continue
        );
        // Past the horizon (an overshooting final report) is terminal too.
        let mut late = population(Direction::Minimize);
        for n in 0..5 {
            late.upsert(member(n, 20, 10.0 * (n as f64 + 1.0), 0.1));
        }
        assert_eq!(
            terminal.on_report(&late, &worst, 20, &[99.0]).unwrap(),
            Decision::Continue
        );
        // An interior boundary below the horizon is unaffected.
        let interior = Pbt::try_new(10).unwrap().with_horizon(20);
        assert_eq!(
            interior.on_report(&v, &worst, 10, &[99.0]).unwrap(),
            Pbt::try_new(10)
                .unwrap()
                .on_report(&v, &worst, 10, &[99.0])
                .unwrap()
        );
        // Step 0 is the start line, never a final report.
        assert!(matches!(
            Pbt::try_new(10)
                .unwrap()
                .with_horizon(0)
                .on_report(&v, &worst, 10, &[99.0]),
            Err(Error::InvalidSpace(_))
        ));
    }

    /// A fully tied population never exploits under the strict default; the
    /// seeded policy exploits about its bottom quantile, reproducibly.
    #[test]
    fn a_seeded_tie_break_lets_a_tied_population_exploit() {
        let mut tied = view(Direction::Maximize);
        for n in 0..9 {
            tied.upsert(member(n, 10, 0.0, 0.1 * (n as f64 + 1.0)));
        }
        // n = 10: n_bottom = 2, so the expected exploit rate is 2/10.
        let strict = Pbt::try_new(10).unwrap();
        let seeded = Pbt::try_new(10).unwrap().with_tie_break(TieBreak::Seeded);
        assert_eq!(strict.tie_break(), TieBreak::Strict);
        let mut forks = 0;
        for number in 0..400 {
            let meta =
                TrialMeta::new_with_study_seed(TrialId::new(9), TrialNumber::new(number), 42);
            assert_eq!(
                strict.on_report(&tied, &meta, 10, &[0.0]).unwrap(),
                Decision::Continue
            );
            let decision = seeded.on_report(&tied, &meta, 10, &[0.0]).unwrap();
            assert_eq!(
                decision,
                seeded.on_report(&tied, &meta, 10, &[0.0]).unwrap()
            );
            if matches!(decision, Decision::Fork { .. }) {
                forks += 1;
            }
        }
        assert!(
            (50..=110).contains(&forks),
            "{forks}/400 tied reporters forked"
        );

        // Without ties the seeded policy decides exactly as the strict one,
        // parent and mutation included.
        let v = population(Direction::Minimize);
        for value in [5.0, 25.0, 99.0] {
            for number in 0..16 {
                let meta = reporter(number);
                assert_eq!(
                    seeded.on_report(&v, &meta, 10, &[value]).unwrap(),
                    strict.on_report(&v, &meta, 10, &[value]).unwrap()
                );
            }
        }
    }

    /// The interval starts after resource step zero, even though zero is a multiple of it.
    #[test]
    fn pbt_does_not_decide_at_step_zero() {
        let mut study = view(Direction::Minimize);
        for (number, value) in [10.0, 20.0, 30.0, 40.0, 50.0].into_iter().enumerate() {
            study.upsert(member(number as u64, 0, value, 0.1));
        }

        let decision = Pbt::try_new(10)
            .unwrap()
            .on_report(&study, &reporter(5), 0, &[99.0])
            .unwrap();

        assert_eq!(decision, Decision::Continue);
    }

    /// A zero bottom quantile has no candidates, even when the reporter diverges.
    #[test]
    fn a_zero_bottom_quantile_cannot_fork_a_diverged_reporter() {
        let study = population(Direction::Minimize);
        let decision = Pbt::try_new(10)
            .unwrap()
            .with_bottom_fraction(0.0)
            .on_report(&study, &reporter(5), 10, &[f64::NAN])
            .unwrap();

        assert_eq!(decision, Decision::Continue);
    }

    /// Six total trials and a bottom fraction of 0.34 require four rank slots;
    /// three peers beat 40, so its single tied slot decides whether it forks.
    #[test]
    fn seeded_single_peer_ties_use_both_rank_positions() {
        let mut study = view(Direction::Minimize);
        for (number, value) in [10.0, 20.0, 30.0, 40.0, 50.0].into_iter().enumerate() {
            study.upsert(member(number as u64, 10, value, 0.1));
        }
        let scheduler = Pbt::try_new(10)
            .unwrap()
            .with_bottom_fraction(0.34)
            .with_tie_break(TieBreak::Seeded);

        let fork = scheduler
            .on_report(
                &study,
                &TrialMeta::new(TrialId::new(9), TrialNumber::new(5), 0),
                10,
                &[40.0],
            )
            .unwrap();
        let continue_decision = scheduler
            .on_report(
                &study,
                &TrialMeta::new(TrialId::new(9), TrialNumber::new(5), 1),
                10,
                &[40.0],
            )
            .unwrap();

        assert!(matches!(
            fork,
            Decision::Fork { parent, .. } if parent == TrialId::new(100)
        ));
        assert_eq!(continue_decision, Decision::Continue);
    }

    /// Four peers beat 45, short of the five needed for the bottom one of six ranks.
    #[test]
    fn seeded_tie_break_does_not_invent_a_tie() {
        let study = population(Direction::Minimize);
        let decision = Pbt::try_new(10)
            .unwrap()
            .with_tie_break(TieBreak::Seeded)
            .on_report(
                &study,
                &TrialMeta::new(TrialId::new(9), TrialNumber::new(5), 42),
                10,
                &[45.0],
            )
            .unwrap();

        assert_eq!(decision, Decision::Continue);
    }

    /// Ten total ranks make value 8 the eighth; it remains in the top eight after
    /// excluding the rank-seven reporter from the donor count.
    #[test]
    fn a_reporter_is_removed_from_donor_rank_counts() {
        let mut study = view(Direction::Minimize);
        for (number, value) in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0]
            .into_iter()
            .enumerate()
        {
            study.upsert(member(number as u64, 10, value, 0.1));
        }
        let mut reporting_trial = FrozenTrial::new(TrialId::new(9), TrialNumber::new(99), STUDY, 0);
        reporting_trial.state = TrialState::Complete;
        reporting_trial.intermediates = vec![Intermediate {
            step: 10,
            values: vec![7.0],
        }];
        study.upsert(reporting_trial);
        let scheduler = Pbt::try_new(10)
            .unwrap()
            .with_bottom_fraction(0.4)
            .with_top_fraction(0.8);

        let decision = scheduler
            .on_report(
                &study,
                &TrialMeta::new(TrialId::new(9), TrialNumber::new(99), 6),
                10,
                &[7.0],
            )
            .unwrap();

        assert!(matches!(
            decision,
            Decision::Fork { parent, .. } if parent == TrialId::new(106)
        ));
    }

    /// The synthetic-population oracle: eight members train in lockstep on a
    /// landscape whose loss is the squared log-distance of `lr` from `1e-2`.
    /// Each boundary reports the whole population in one batch, and every
    /// `Fork` is executed the way an external trainer would, by adopting the
    /// mutated `lr`. Across 64 seeds the population's median log-distance to
    /// the optimum must shrink.
    #[test]
    fn batched_pbt_moves_a_synthetic_population_toward_the_optimum() {
        const MEMBERS: usize = 8;
        const BOUNDARIES: u64 = 12;
        const SEEDS: u64 = 64;
        let distance = |lr: f64| (lr.log10() + 2.0).abs();
        let median = |lrs: &[f64]| {
            let mut d: Vec<f64> = lrs.iter().map(|&lr| distance(lr)).collect();
            d.sort_by(f64::total_cmp);
            (d[MEMBERS / 2 - 1] + d[MEMBERS / 2]) / 2.0
        };
        let mut wins = 0;
        for seed in 0..SEEDS {
            let pbt = Pbt::try_new(10).unwrap();
            let mut rng = seed::rng_from_seed(seed::seed_for(seed, 0, Stream::Custom(9)));
            let mut lrs: Vec<f64> = (0..MEMBERS)
                .map(|_| 10f64.powf(rng.random_range(-4.0..0.0)))
                .collect();
            let initial = median(&lrs);
            let mut study = view(Direction::Minimize);
            for boundary in 1..=BOUNDARIES {
                let step = boundary * 10;
                let mut reports = Vec::with_capacity(MEMBERS);
                for (n, &lr) in lrs.iter().enumerate() {
                    let loss = distance(lr).powi(2);
                    let mut trial = member(n as u64, step, loss, lr);
                    trial.state = TrialState::Running;
                    trial.intermediates.clear();
                    reports.push(PopulationReport::new(trial.meta(seed), step, vec![loss]));
                    study.upsert(trial);
                }
                let decisions = pbt.on_population_report(&study, &reports).unwrap();
                assert_eq!(decisions.len(), MEMBERS);
                for (n, decision) in decisions.iter().enumerate() {
                    if let Decision::Fork { mutation, .. } = &decision.decision {
                        lrs[n] = mutation.get("lr").and_then(ParamValue::as_f64).unwrap();
                    }
                }
            }
            if median(&lrs) < initial {
                wins += 1;
            }
        }
        // Measured 64/64; the bar keeps headroom below it. Ignoring every
        // `Fork` leaves the median where it started, so this bites.
        assert!(wins >= 58, "population improved in {wins}/{SEEDS} seeds");
    }
}
