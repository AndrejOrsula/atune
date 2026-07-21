//! The DEHB oracle's driver: prove [`Dehb`] finds a better configuration
//! than random search **per resource unit spent**, not per trial.
//!
//! This is to DEHB what [`pbt_bench`](crate::pbt_bench) is to PBT and
//! [`scheduler_bench`](crate::scheduler_bench) is to the pruners
//! — DEHB is a **multi-fidelity** optimizer: its
//! claim is not "better points per trial" — it is "better points per *env-step*",
//! earned by evaluating most configurations at a cheap low fidelity and spending
//! the expensive full budget only on the survivors.
//! So every
//! comparison here is at a matched **total resource budget**
//! ([`Budget::with_fidelity_units`]), never at a matched trial count — at a
//! matched trial count DEHB would silently be handed `max/min` times the compute
//! (9× on the default ladder, 27× on the wide one), which would prove nothing.
//!
//! # The multi-fidelity problem
//!
//! [`MultiFidelity`] wraps one of the standard synthetic surfaces
//! ([`Problem::sphere`], [`Problem::rastrigin`]) as its **full-fidelity truth**
//! and adds the two things that make a problem multi-fidelity at all:
//!
//! - a **correlated cheap proxy**. A configuration evaluated at fidelity `b`
//!   reads as `f(x) + decay(b)·(bias(x) + wobble)`, where `bias(x)` is a smooth
//!   bowl centred *off* the true optimum. A cheap evaluation therefore ranks
//!   configurations *correlated with — but not identical to —* the truth, which
//!   is exactly the property multi-fidelity search exploits and the property a
//!   too-easy fixture would fake. [`rank_correlation`](MultiFidelity::rank_correlation)
//!   measures it, and the oracle pins it into a band so the difficulty of the
//!   fixture cannot silently drift.
//! - a **learning-curve decay**: `decay(b) = (b_max/b − 1) / (b_max/b_min − 1)`,
//!   so the proxy's error is full at `b_min`, has mostly burned off by the time
//!   the ladder reaches `b_max/η`, and is **exactly zero at `b_max`**. The
//!   full-budget evaluation is the ground truth, which is what makes the
//!   incumbent rule below fair to every searcher.
//!
//! # How quality is measured (the same rule for every searcher)
//!
//! The **incumbent** is the best configuration a run has evaluated *at the
//! maximum fidelity*, and its quality is that configuration's true value. Both
//! halves matter:
//!
//! - a run may only claim a configuration it actually paid full budget for — so
//!   a lucky low-fidelity reading can never become the headline number;
//! - and because the full-budget observation is exact, "best observed at
//!   `b_max`" *is* "best true among the fully-evaluated", with no selection on
//!   information the searcher did not have.
//!
//! [`MfReport::curve`] records that incumbent against **cumulative units**, so
//! the two claims the oracle asserts are both readable off one run:
//! quality-at-matched-budget ([`MfReport::incumbent_true`]) and
//! budget-to-matched-quality ([`MfReport::units_to_reach`]).
//!
//! # How DEHB drives the fidelity through the real loop
//!
//! Each atune trial is one DEHB *job*: the sampler breeds a configuration for a
//! target fidelity and the objective runs it to exactly that budget —
//! [`Dehb::target_fidelity`] is the hand-off, and `ctx.report(fidelity, …)` both
//! records the value and charges the study's fidelity budget (the loop charges a
//! trial its highest reported step). Successive halving lives *inside* DEHB (its
//! promotion queue), so no pruner is paired here: the multi-fidelity gating is
//! the schedule itself, and pairing a
//! [`HyperbandPruner`](atune_core::scheduler::HyperbandPruner) over the same
//! ladder would be a second, redundant realization of it.
//!
//! # The baselines
//!
//! | Baseline | What it isolates |
//! |---|---|
//! | [`run_full_fidelity`] with [`SamplerKind::Random`] | plain random search — the claim "DEHB beats random at a matched **unit** budget" |
//! | [`run_full_fidelity`] with [`SamplerKind::Tpe`] | a *strong* full-fidelity-only searcher — it is what keeps the claim honest about where DEHB does **not** win |
//! | [`run_on_ladder`] | the identical DEHB fidelity schedule with **random** configurations instead of DE-bred ones — isolates what differential evolution adds on top of the multi-fidelity schedule |
//! | [`run_dehb`] with [`DeKnobs::degenerate`] | DEHB whose DE is crippled (`F = 0`, `CR = 0`: the child is its own target) — the regression sentinel |
//!
//! # Why DEHB is not a [`SamplerKind`]
//!
//! The sampler gate ([`harness`](crate::harness), [`SamplerKind`],
//! `tests/regression.rs`) compares samplers at a matched **trial count**. Adding
//! `Dehb` there would hand it `max_fidelity / min_fidelity` times the compute of
//! every other sampler and call the result a win — the exact mistake this module
//! exists to avoid. `Dehb` therefore has its own surface, on its own axis, and
//! the trial-count gate keeps guarding the single-fidelity samplers only.
//!
//! # Determinism
//!
//! Every run is single-worker (`parallelism(1)`) with a fixed study seed, a
//! [`ManualClock`], and a pure objective (the proxy wobble is a seeded hash of the
//! configuration, the fidelity and the seed), so a whole run — trial order,
//! fidelity schedule, incumbent and unit curve — is reproducible. DEHB is
//! history-dependent and stateful, so it gets single-worker determinism plus
//! replayability, never trial-number-indexed determinism
//! the oracle pins the single-worker property
//! and says nothing stronger.

use crate::problem::Problem;
use crate::sampler::SamplerKind;
use atune_core::Result;
use atune_core::clock::ManualClock;
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::sampler::{Dehb, Sampler};
use atune_core::space::{Assignment, SpaceSchema};
use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
use atune_core::trial::TrialMeta;
use std::sync::Arc;

/// The reduction factor every fixture uses — Hyperband's standard `η = 3`.
pub const ETA: u32 = 3;

/// The DE knobs a run is driven with.
///
/// Exposed so the oracle can build the **degenerate** sampler its regression
/// sentinel needs: a DEHB whose differential evolution has been switched off
/// still runs the whole multi-fidelity schedule, so it isolates how much of the
/// margin the DE actually earns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeKnobs {
    /// The scale factor `F` of the rand/1 mutation `x_r1 + F·(x_r2 − x_r3)`.
    pub f: f64,
    /// The binomial crossover rate `CR`.
    pub cr: f64,
}

impl DeKnobs {
    /// The DEHB reference defaults (`F = CR = 0.5`) — what
    /// [`Dehb::new`](atune_core::sampler::Dehb::new) builds.
    #[must_use]
    pub const fn reference() -> Self {
        Self { f: 0.5, cr: 0.5 }
    }

    /// The crippled DE the sentinel uses: `F = 0` collapses the mutant onto a
    /// single donor and `CR = 0` keeps every coordinate of the target but the one
    /// `j_rand` forces — so a child is (all but one coordinate of) the individual
    /// it targeted, and the populations stop exploring.
    #[must_use]
    pub const fn degenerate() -> Self {
        Self { f: 0.0, cr: 0.0 }
    }
}

impl Default for DeKnobs {
    /// [`DeKnobs::reference`].
    fn default() -> Self {
        Self::reference()
    }
}

// ===================================================== the multi-fidelity problem

/// A standard synthetic surface plus a cheap, correlated low-fidelity proxy.
///
/// See the [module documentation](self) for the model. Build one with
/// [`MultiFidelity::bowl`] (smooth, unimodal) or [`MultiFidelity::rugged`]
/// (multimodal), and read its ladder with
/// [`fidelities`](MultiFidelity::fidelities).
#[derive(Debug, Clone)]
pub struct MultiFidelity {
    /// The full-fidelity truth.
    base: Problem,
    /// The declared search space, built once from `base`.
    schema: SpaceSchema,
    /// The cheapest fidelity on the ladder.
    min_fidelity: u64,
    /// The full budget: the fidelity at which the observation is exact.
    max_fidelity: u64,
    /// The amplitude of the low-fidelity bias bowl.
    bias: f64,
    /// The amplitude of the low-fidelity observation wobble.
    noise: f64,
    /// The centre of the bias bowl, in unit coordinates — deliberately *not* the
    /// true optimum, so the cheap proxy's optimum is displaced.
    centre: Vec<f64>,
}

impl MultiFidelity {
    /// Builds a multi-fidelity problem over `base`.
    ///
    /// `bias` is the amplitude of the displaced proxy bowl and `noise` the
    /// amplitude of the per-evaluation wobble; both are scaled by
    /// [`decay`](MultiFidelity::decay) and vanish at the top fidelity.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if `base`'s
    /// schema is malformed (the built-in problems' never are) or the ladder is
    /// degenerate (`min_fidelity` zero, or not below `max_fidelity`).
    pub fn new(
        base: Problem,
        min_fidelity: u64,
        max_fidelity: u64,
        bias: f64,
        noise: f64,
    ) -> Result<Self> {
        let schema = base.schema()?;
        if min_fidelity == 0 || min_fidelity >= max_fidelity {
            return Err(atune_core::Error::InvalidSpace(format!(
                "a multi-fidelity ladder needs 0 < min ({min_fidelity}) < max ({max_fidelity})"
            )));
        }
        // The proxy bowl's centre alternates 0.25 / 0.75 in unit space, so it sits
        // off the true optimum in every dimension (the built-in surfaces all
        // minimize at the domain centre, u = 0.5).
        let centre = (0..schema.len())
            .map(|i| if i % 2 == 0 { 0.25 } else { 0.75 })
            .collect();
        Ok(Self {
            base,
            schema,
            min_fidelity,
            max_fidelity,
            bias,
            noise,
            centre,
        })
    }

    /// The **smooth bowl** fixture: a 4-D sphere over the `1 → 9` ladder.
    ///
    /// The canonical separator — if a sampler cannot beat random here, nothing
    /// else it does matters ([`Problem::sphere`]). The bias amplitude (`120`,
    /// against a true range of ~`105`) is deliberately large: it puts the
    /// among-the-good-configs rank correlation near `0.67`, so the cheap
    /// evaluations are genuinely informative *and* genuinely misleading, and no
    /// searcher can simply read the answer off the bottom rung.
    ///
    /// # Errors
    ///
    /// As [`new`](MultiFidelity::new); never in practice.
    pub fn bowl() -> Result<Self> {
        Self::new(Problem::sphere(4), 1, 9, 120.0, 2.0)
    }

    /// The **multimodal** fixture: a 3-D Rastrigin over the `1 → 9` ladder.
    ///
    /// A grid of local minima inside a smooth global bowl ([`Problem::rastrigin`]),
    /// so the cheap proxy is not merely a shifted bowl but a shifted bowl over a
    /// rugged surface — the honest counterpart to [`bowl`](MultiFidelity::bowl).
    ///
    /// # Errors
    ///
    /// As [`new`](MultiFidelity::new); never in practice.
    pub fn rugged() -> Result<Self> {
        Self::new(Problem::rastrigin(3), 1, 9, 60.0, 1.0)
    }

    /// The **wide-ladder** fixture: the same 4-D sphere over `1 → 27`, so the
    /// cheapest rung costs a twenty-seventh of a full evaluation.
    ///
    /// Four fidelities instead of three — a full Hyperband cycle costs `405`
    /// units here against `72` on [`bowl`](MultiFidelity::bowl), so the DE sees
    /// far fewer generations per unit budget. It exists to show the result is not
    /// an artefact of one ladder shape.
    ///
    /// # Errors
    ///
    /// As [`new`](MultiFidelity::new); never in practice.
    pub fn wide_bowl() -> Result<Self> {
        Self::new(Problem::sphere(4), 1, 27, 120.0, 2.0)
    }

    /// The problem's label (the wrapped surface's).
    #[must_use]
    pub fn name(&self) -> &str {
        self.base.name()
    }

    /// The declared search space.
    #[must_use]
    pub const fn schema(&self) -> &SpaceSchema {
        &self.schema
    }

    /// The cheapest fidelity on the ladder.
    #[must_use]
    pub const fn min_fidelity(&self) -> u64 {
        self.min_fidelity
    }

    /// The full budget — the fidelity at which an observation is exact.
    #[must_use]
    pub const fn max_fidelity(&self) -> u64 {
        self.max_fidelity
    }

    /// The geometric ladder DEHB runs on, `[min·η⁰, …, max]`.
    ///
    /// # Errors
    ///
    /// As [`Dehb::new`](atune_core::sampler::Dehb::new).
    pub fn fidelities(&self) -> Result<Vec<u64>> {
        Ok(self.dehb(DeKnobs::reference())?.fidelities().to_vec())
    }

    /// The **true** (full-fidelity) objective at `point` — the ground truth every
    /// report is scored against.
    #[must_use]
    pub fn true_value(&self, point: &Assignment) -> f64 {
        self.base.eval(point)
    }

    /// How much of the low-fidelity error survives at fidelity `b`:
    /// `(b_max/b − 1) / (b_max/b_min − 1)`, clamped to `[0, 1]`.
    ///
    /// `1` at the cheapest fidelity, `0` exactly at the full budget, and — being
    /// a `1/b` curve — mostly burned off one rung below the top. This is the
    /// standard shape of a learning curve's remaining error, which is what a
    /// fidelity *is*.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        reason = "a fidelity is a resource count in the tens or thousands, exact in f64"
    )]
    pub fn decay(&self, fidelity: u64) -> f64 {
        if fidelity >= self.max_fidelity {
            return 0.0;
        }
        let b = fidelity.max(1) as f64;
        let top = self.max_fidelity as f64;
        let bottom = self.min_fidelity.max(1) as f64;
        let span = top / bottom - 1.0;
        if span <= 0.0 {
            return 0.0;
        }
        ((top / b - 1.0) / span).clamp(0.0, 1.0)
    }

    /// What a run of `point` at fidelity `fidelity` **reports**.
    ///
    /// `f(x) + decay(b)·(bias(x) + noise·wobble)`: exact at the full budget,
    /// biased and wobbly below it. Pure and total — a malformed assignment yields
    /// `NaN` through [`Problem::eval`] rather than panicking.
    #[must_use]
    pub fn observe(&self, point: &Assignment, fidelity: u64, seed: u64) -> f64 {
        let truth = self.true_value(point);
        let decay = self.decay(fidelity);
        if decay <= 0.0 {
            return truth;
        }
        let units = self.unit_coords(point);
        let wobble = self.noise * unit_noise(config_key(&units), fidelity, seed);
        decay.mul_add(self.bias_at(&units) + wobble, truth)
    }

    /// The displaced proxy bowl at unit coordinates `units`:
    /// `bias · mean_i (uᵢ − cᵢ)²`.
    #[allow(
        clippy::cast_precision_loss,
        reason = "the dimension count is tiny; casting it to f64 is exact"
    )]
    fn bias_at(&self, units: &[f64]) -> f64 {
        if units.is_empty() {
            return 0.0;
        }
        let sum: f64 = units
            .iter()
            .zip(&self.centre)
            .map(|(u, c)| (u - c) * (u - c))
            .sum();
        self.bias * sum / units.len() as f64
    }

    /// The point's coordinates in the transform layer's unit hypercube.
    ///
    /// A missing or wrong-kinded parameter contributes `0.5` (the neutral
    /// coordinate) rather than aborting: the true value already went `NaN` for
    /// such an assignment, so the proxy term need not fail twice.
    fn unit_coords(&self, point: &Assignment) -> Vec<f64> {
        self.schema
            .iter()
            .map(|spec| {
                point
                    .get(spec.name())
                    .and_then(|value| spec.distribution().to_unit(value).ok())
                    .unwrap_or(0.5)
            })
            .collect()
    }

    /// Spearman rank correlation between what a run **sees** at `fidelity` and the
    /// **truth**, over `samples` uniform draws — how informative the cheap proxy
    /// is.
    ///
    /// `1.0` would mean the low fidelity ranks configurations exactly as the full
    /// budget does (a fixture that hands multi-fidelity search a free win); `0.0`
    /// would mean the cheap evaluations are noise (nothing to exploit). A real
    /// problem sits in between, and the oracle pins the band.
    #[must_use]
    pub fn rank_correlation(&self, fidelity: u64, samples: usize, seed: u64) -> f64 {
        let (observed, truth) = self.sample_pairs(fidelity, samples, seed);
        spearman(&observed, &truth)
    }

    /// The same correlation restricted to the best `fraction` of the sample by
    /// **true** value — how informative the cheap proxy is *among configurations
    /// that are already good*, which is the regime a search spends its budget in.
    ///
    /// Always lower than the global [`rank_correlation`](MultiFidelity::rank_correlation):
    /// once the true values are close together, the proxy's displaced bowl
    /// dominates the ordering. This is the number that says the fixture is not
    /// handing multi-fidelity search a free win.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the sample count is a test-scale integer and the product is clamped into [0, samples]"
    )]
    pub fn rank_correlation_top(
        &self,
        fidelity: u64,
        samples: usize,
        seed: u64,
        fraction: f64,
    ) -> f64 {
        let (observed, truth) = self.sample_pairs(fidelity, samples, seed);
        let mut order: Vec<usize> = (0..truth.len()).collect();
        order.sort_by(|&i, &j| truth[i].total_cmp(&truth[j]));
        let keep = ((samples as f64 * fraction.clamp(0.0, 1.0)) as usize).max(2);
        let kept: Vec<usize> = order.into_iter().take(keep).collect();
        let o: Vec<f64> = kept.iter().map(|&i| observed[i]).collect();
        let t: Vec<f64> = kept.iter().map(|&i| truth[i]).collect();
        spearman(&o, &t)
    }

    /// `samples` uniform draws, as `(observed at fidelity, true)` pairs.
    fn sample_pairs(&self, fidelity: u64, samples: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut observed = Vec::with_capacity(samples);
        let mut truth = Vec::with_capacity(samples);
        for i in 0..samples {
            let mut point = Assignment::new();
            for (k, spec) in self.schema.iter().enumerate() {
                let u = unit_draw(seed, ((i as u64) << 8) | k as u64);
                if let Ok(value) = spec.distribution().from_unit(u) {
                    point.insert(spec.name(), value);
                }
            }
            observed.push(self.observe(&point, fidelity, seed));
            truth.push(self.true_value(&point));
        }
        (observed, truth)
    }

    /// A [`Dehb`] over this problem's ladder with the given DE knobs.
    ///
    /// # Errors
    ///
    /// As [`Dehb::with_eta`](atune_core::sampler::Dehb::with_eta).
    pub fn dehb(&self, knobs: DeKnobs) -> Result<Dehb> {
        Ok(Dehb::with_eta(self.min_fidelity, self.max_fidelity, ETA)?
            .with_mutation_factor(knobs.f)
            .with_crossover_prob(knobs.cr))
    }
}

// ================================================================== the report

/// One evaluated trial, as the oracle reads it back.
#[derive(Debug, Clone, PartialEq)]
pub struct MfTrial {
    /// The per-study trial number (also its order — one worker).
    pub number: u64,
    /// The fidelity it ran to, which is the resource it was charged.
    pub fidelity: u64,
    /// What it reported (biased below the full budget).
    pub observed: f64,
    /// Its **true** full-fidelity value, recomputed from the stored parameters —
    /// the ground truth the searcher did not see unless `fidelity` was the top.
    pub truth: f64,
}

/// What one search run achieved, in resource units.
#[derive(Debug, Clone, PartialEq)]
pub struct MfReport {
    /// A short label for the searcher (`dehb`, `random`, `tpe`, …).
    pub label: String,
    /// Total fidelity units spent — the sum over trials of the budget each ran to.
    /// This is the axis every comparison here is matched on.
    pub units_spent: u64,
    /// Every trial, in trial order.
    pub trials: Vec<MfTrial>,
    /// The **true** value of the incumbent — the best configuration this run
    /// evaluated at the full budget. `f64::INFINITY` if it never reached the top
    /// fidelity.
    pub incumbent_true: f64,
    /// `(cumulative units, incumbent true value)` after every trial, in trial
    /// order. The curve both claims are read off.
    pub curve: Vec<(u64, f64)>,
}

impl MfReport {
    /// The fewest units at which the incumbent was already at least as good as
    /// `target` — `None` if the run never reached it.
    ///
    /// The budget-efficiency answer: "how much compute did this searcher need to
    /// match that quality".
    #[must_use]
    pub fn units_to_reach(&self, target: f64) -> Option<u64> {
        self.curve
            .iter()
            .find(|(_, best)| *best <= target)
            .map(|(units, _)| *units)
    }

    /// How many trials ran.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        self.trials.len()
    }

    /// How many trials ran at exactly `fidelity`.
    #[must_use]
    pub fn evaluations_at(&self, fidelity: u64) -> usize {
        self.trials
            .iter()
            .filter(|t| t.fidelity == fidelity)
            .count()
    }

    /// The units spent on trials that ran at exactly `fidelity`.
    #[must_use]
    pub fn units_at(&self, fidelity: u64) -> u64 {
        self.trials
            .iter()
            .filter(|t| t.fidelity == fidelity)
            .fold(0_u64, |sum, t| sum.saturating_add(t.fidelity))
    }

    /// The best **true** value among the trials that ran at exactly `fidelity` —
    /// how good the configurations this run chose to spend that budget on really
    /// were. `f64::INFINITY` if none did.
    #[must_use]
    pub fn best_true_at(&self, fidelity: u64) -> f64 {
        self.trials
            .iter()
            .filter(|t| t.fidelity == fidelity)
            .map(|t| t.truth)
            .fold(f64::INFINITY, f64::min)
    }
}

// ================================================================== the drivers

/// Runs **DEHB** over `problem` until the fidelity budget is spent.
///
/// One trial = one DEHB job: [`Dehb::target_fidelity`] says what budget the
/// configuration was bred for, the objective runs it to exactly that budget, and
/// `report(fidelity, …)` charges it. The loop stops asking once the study has
/// spent `unit_budget` units, so a run ends within one job's fidelity of the cap
/// (the report states the units it actually spent, and the oracle asserts the
/// baselines were not handed *fewer*).
///
/// # Errors
///
/// Anything the study loop, storage or the sampler reports.
pub fn run_dehb(
    problem: &MultiFidelity,
    knobs: DeKnobs,
    unit_budget: u64,
    seed: u64,
) -> Result<MfReport> {
    let dehb = Arc::new(problem.dehb(knobs)?);
    let study = build_study(
        "dehb-oracle",
        problem,
        seed,
        unit_budget,
        Arc::clone(&dehb) as Arc<dyn Sampler>,
    )?;

    let sampler = Arc::clone(&dehb);
    let top = problem.max_fidelity();
    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let point = suggest_point(problem, ctx)?;
        // A trial whose job the sampler did not record (only reachable if the
        // space were empty) runs at the full budget — the conservative choice.
        let fidelity = sampler
            .target_fidelity(ctx.meta().number.get())
            .unwrap_or(top);
        let observed = problem.observe(&point, fidelity, seed);
        ctx.report(fidelity, &[observed])?;
        Ok(observed.into())
    })?;

    report_from_study(problem, &study, "dehb")
}

/// Runs a **full-fidelity-only** search: every trial pays the full budget.
///
/// The classic baseline — plain random search with
/// [`SamplerKind::Random`], or a strong learning searcher with
/// [`SamplerKind::Tpe`] — at the same total unit budget DEHB is given.
///
/// # Errors
///
/// As [`run_dehb`].
pub fn run_full_fidelity(
    problem: &MultiFidelity,
    kind: SamplerKind,
    unit_budget: u64,
    seed: u64,
) -> Result<MfReport> {
    let study = build_study("full-fidelity", problem, seed, unit_budget, kind.build())?;
    let top = problem.max_fidelity();
    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let point = suggest_point(problem, ctx)?;
        let observed = problem.observe(&point, top, seed);
        ctx.report(top, &[observed])?;
        Ok(observed.into())
    })?;

    report_from_study(problem, &study, kind.label())
}

/// Runs a searcher on **DEHB's own fidelity schedule** — the DE ablation.
///
/// Trial `n` runs at the fidelity DEHB's `n`-th job would have used
/// ([`fidelity_schedule`]), but the configuration comes from `kind` (uniform
/// random, say) instead of DE. The difference between this and [`run_dehb`] at
/// the same unit budget is exactly what differential evolution contributes on
/// top of the multi-fidelity schedule.
///
/// # Errors
///
/// As [`run_dehb`].
pub fn run_on_ladder(
    problem: &MultiFidelity,
    kind: SamplerKind,
    unit_budget: u64,
    seed: u64,
) -> Result<MfReport> {
    // One job per unit at worst (the cheapest rung costs `min_fidelity`), so this
    // is always long enough for the run the budget allows.
    let jobs =
        usize::try_from(unit_budget / problem.min_fidelity().max(1) + 1).unwrap_or(usize::MAX);
    let schedule = fidelity_schedule(problem, jobs, seed)?;
    let study = build_study("ladder", problem, seed, unit_budget, kind.build())?;
    let top = problem.max_fidelity();

    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let point = suggest_point(problem, ctx)?;
        let index = usize::try_from(ctx.meta().number.get()).unwrap_or(usize::MAX);
        let fidelity = schedule.get(index).copied().unwrap_or(top);
        let observed = problem.observe(&point, fidelity, seed);
        ctx.report(fidelity, &[observed])?;
        Ok(observed.into())
    })?;

    report_from_study(problem, &study, &format!("ladder-{}", kind.label()))
}

/// The fidelity DEHB assigns to each of its first `jobs` jobs.
///
/// DEHB's bracket cursor advances one job per ask and depends only on the
/// schedule — never on what the population learned — so this shadow run
/// reproduces the fidelity sequence of a *real* DEHB run exactly (a property the
/// unit tests assert). That is what lets [`run_on_ladder`] replay the identical
/// resource schedule under a different config generator.
///
/// # Errors
///
/// As [`Dehb::new`](atune_core::sampler::Dehb::new), plus whatever the sampler
/// reports while breeding.
pub fn fidelity_schedule(problem: &MultiFidelity, jobs: usize, seed: u64) -> Result<Vec<u64>> {
    let dehb = problem.dehb(DeKnobs::reference())?;
    let view = StudyView::new(
        StudyId::new(0),
        vec![Direction::Minimize],
        Some(problem.schema().clone()),
    );
    let mut schedule = Vec::with_capacity(jobs);
    for n in 0..jobs as u64 {
        let meta = TrialMeta::derive(TrialId::new(n + 1), TrialNumber::new(n), seed);
        let space = dehb.infer_relative_space(&view)?;
        dehb.sample_relative(&view, &meta, &space)?;
        schedule.push(dehb.target_fidelity(n).unwrap_or(problem.max_fidelity()));
    }
    Ok(schedule)
}

/// Builds the single-worker, fidelity-budgeted study every driver runs.
fn build_study(
    name: &str,
    problem: &MultiFidelity,
    seed: u64,
    unit_budget: u64,
    sampler: Arc<dyn Sampler>,
) -> Result<Study> {
    let config = StudyConfig::new(name)
        .with_seed(seed)
        .with_directions([Direction::Minimize])?
        .with_space(problem.schema().clone());
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(sampler)
        .budget(Budget::unbounded().with_fidelity_units(unit_budget))
        .create(config)
}

/// Suggests every declared parameter, in schema order, and returns the point.
///
/// Going through [`TrialCtx::suggest`](atune_core::objective::TrialCtx::suggest)
/// with the declared distribution is what makes the sampler's joint (relative)
/// draw the value the objective sees — the same path a
/// `#[derive(Space)]` config takes.
fn suggest_point(problem: &MultiFidelity, ctx: &mut TrialCtx<'_>) -> Result<Assignment> {
    let mut point = Assignment::new();
    for spec in problem.schema() {
        let value = ctx.suggest(spec.name(), spec.distribution())?;
        point.insert(spec.name(), value);
    }
    Ok(point)
}

/// Reads the run back from storage and builds its unit curve.
///
/// A trial is charged its highest reported step (the loop's own fidelity
/// accounting), and only a trial that ran at the top fidelity can move the
/// incumbent.
fn report_from_study(problem: &MultiFidelity, study: &Study, label: &str) -> Result<MfReport> {
    let view = study.view()?;
    let mut trials: Vec<_> = view.all().collect();
    trials.sort_by_key(|trial| trial.number.get());

    let mut units = 0_u64;
    let mut best = f64::INFINITY;
    let mut curve = Vec::with_capacity(trials.len());
    let mut records = Vec::with_capacity(trials.len());
    for trial in &trials {
        let fidelity = trial
            .intermediates
            .iter()
            .map(|(step, _)| *step)
            .max()
            .unwrap_or(0);
        units = units.saturating_add(fidelity);
        let truth = problem.true_value(&trial.params);
        if fidelity >= problem.max_fidelity() && truth < best {
            best = truth;
        }
        records.push(MfTrial {
            number: trial.number.get(),
            fidelity,
            observed: trial.single_objective_value().unwrap_or(f64::NAN),
            truth,
        });
        curve.push((units, best));
    }

    Ok(MfReport {
        label: label.to_owned(),
        units_spent: units,
        trials: records,
        incumbent_true: best,
        curve,
    })
}

// ============================================================ deterministic bits

/// Spearman rank correlation between two equal-length samples.
///
/// Ranks with average-tie handling, then Pearson on the ranks — the in-house
/// definition; `0.0` for a degenerate sample (fewer than two points, or a
/// constant series) rather than a `NaN` that would silently pass a band check.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "a sample count is a test-scale integer, exact in f64"
)]
fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let (ra, rb) = (ranks(&a[..n]), ranks(&b[..n]));
    let mean = (n as f64 - 1.0) / 2.0;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (x, y) in ra.iter().zip(&rb) {
        let (dx, dy) = (x - mean, y - mean);
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    if va <= 0.0 || vb <= 0.0 {
        return 0.0;
    }
    cov / (va * vb).sqrt()
}

/// Average ranks (`0`-based) of `values`, ties sharing their mean rank.
#[allow(
    clippy::cast_precision_loss,
    reason = "a rank index is a test-scale integer, exact in f64"
)]
fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut out = vec![0.0; values.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && values[order[j]].total_cmp(&values[order[i]]).is_eq() {
            j += 1;
        }
        let shared = ((i + j - 1) as f64) / 2.0;
        for &index in &order[i..j] {
            out[index] = shared;
        }
        i = j;
    }
    out
}

/// A stable key for a configuration, so the same point re-evaluated at the same
/// fidelity sees the same wobble (a training run is reproducible, not re-rolled).
///
/// Quantizes each unit coordinate to 2²⁰ buckets and folds them together.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the coordinate is clamped into [0, 1] before scaling, so the cast is in range"
)]
fn config_key(units: &[f64]) -> u64 {
    let mut hash = 0x9E37_79B9_7F4A_7C15_u64;
    for &u in units {
        let bucket = (u.clamp(0.0, 1.0) * f64::from(1_u32 << 20)) as u64;
        hash = splitmix64(hash ^ bucket.wrapping_mul(0x0000_0100_0000_01B3));
    }
    hash
}

/// A bounded deterministic wobble in `[-1, 1)`, keyed by `(config, fidelity, seed)`.
#[allow(
    clippy::cast_precision_loss,
    reason = "only the top 53 bits are taken, which form an exact f64 mantissa"
)]
fn unit_noise(config: u64, fidelity: u64, seed: u64) -> f64 {
    let hashed = splitmix64(config ^ splitmix64(fidelity ^ splitmix64(seed)));
    2.0_f64.mul_add((hashed >> 11) as f64 / ((1_u64 << 53) as f64), -1.0)
}

/// A deterministic draw in `[0, 1)` keyed by `(seed, index)` — the uniform sample
/// [`MultiFidelity::rank_correlation`] measures over.
#[allow(
    clippy::cast_precision_loss,
    reason = "only the top 53 bits are taken, which form an exact f64 mantissa"
)]
fn unit_draw(seed: u64, index: u64) -> f64 {
    let hashed = splitmix64(seed ^ splitmix64(index.wrapping_add(0x9E37_79B9)));
    (hashed >> 11) as f64 / ((1_u64 << 53) as f64)
}

/// The `SplitMix64` finalizer — used only to fabricate reproducible benchmark
/// noise, never to seed a study (that is
/// [`seed_for`](atune_core::seed::seed_for)'s job).
const fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "unit tests may panic, compare exact constants and cast small counts"
)]
mod tests {
    use super::{DeKnobs, MultiFidelity, fidelity_schedule, run_dehb, run_full_fidelity};
    use crate::sampler::SamplerKind;

    #[test]
    fn the_full_budget_observation_is_exact_and_cheaper_ones_are_not() {
        let problem = MultiFidelity::bowl().unwrap();
        let mut point = atune_core::space::Assignment::new();
        for spec in problem.schema() {
            point.insert(spec.name(), spec.distribution().from_unit(0.3).unwrap());
        }
        let truth = problem.true_value(&point);
        assert_eq!(
            problem.observe(&point, 27, 1),
            truth,
            "top fidelity is exact"
        );
        assert_ne!(
            problem.observe(&point, 1, 1),
            truth,
            "the cheap proxy is biased"
        );
        // Decay falls monotonically with the fidelity and hits zero at the top.
        assert_eq!(problem.decay(1), 1.0);
        assert!(problem.decay(3) < problem.decay(1));
        assert!(problem.decay(9) < problem.decay(3));
        assert_eq!(problem.decay(27), 0.0);
    }

    #[test]
    fn the_shadow_schedule_is_the_real_run_s_schedule() {
        let problem = MultiFidelity::bowl().unwrap();
        let report = run_dehb(&problem, DeKnobs::reference(), 200, 5).unwrap();
        let schedule = fidelity_schedule(&problem, report.evaluations(), 5).unwrap();
        let spent: u64 = schedule.iter().take(report.evaluations()).sum();
        assert_eq!(
            spent, report.units_spent,
            "the shadow cursor must match the real one"
        );
    }

    #[test]
    fn a_run_is_reproducible() {
        let problem = MultiFidelity::bowl().unwrap();
        let a = run_dehb(&problem, DeKnobs::reference(), 300, 11).unwrap();
        let b = run_dehb(&problem, DeKnobs::reference(), 300, 11).unwrap();
        assert_eq!(a, b);
        let r1 = run_full_fidelity(&problem, SamplerKind::Random, 300, 11).unwrap();
        let r2 = run_full_fidelity(&problem, SamplerKind::Random, 300, 11).unwrap();
        assert_eq!(r1, r2);
    }
}
