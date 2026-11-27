//! The PBT benchmark checks whether [`Pbt`] discovers a hyperparameter
//! **schedule** on a nonstationary problem and beats the best fixed
//! hyperparameter and random search at a matched budget.
//!
//! This is to PBT what [`scheduler_bench`](crate::scheduler_bench) is to the
//! pruners: it drives the **real study loop** with the **real** `Pbt` scheduler,
//! so the [`Decision::Fork`](atune_core::scheduler::Decision::Fork) path, the
//! checkpoint-reference hand-off and the recorded lineage are all exercised
//! end-to-end, not mocked. PBT only earns its complexity when the best
//! hyperparameter *changes over training*, so the problem here is deliberately
//! **schedule-dependent**: no single fixed learning rate can reach the optimum, a
//! decreasing schedule can, and PBT has to find that schedule by
//! exploit-and-explore.
//!
//! # The schedule-dependent problem
//!
//! Training runs in `segments` (the resource intervals PBT ranks at). A learning
//! rate `lr` used in segment `s` earns a reward that peaks at a segment-specific
//! optimum `x_opt(s)` (in `log10(lr)` space), and `x_opt(s)` **decreases** with
//! `s` — a high learning rate is best early, a low one best late
//! ([`ScheduleProblem`]). The objective a run reports is its *accumulated* reward
//! across the segments it has trained, so:
//!
//! - a **fixed** `lr` held for the whole run can only sit near the optimum of
//!   *some* segments and is off for the rest — its best achievable total is a
//!   compromise ([`ScheduleProblem::best_fixed`]);
//! - a **schedule** that tracks `x_opt(s)` down earns the per-segment peak at
//!   every segment — a total no fixed value reaches
//!   ([`ScheduleProblem::ideal_schedule_total`]).
//!
//! # How PBT realizes a schedule through the loop
//!
//! atune runs the segments as a **chain of trials** — the run-chaining PBT model
//! oniro needs (`run_training(steps=interval)` → `run_training_resume`). Each
//! trial trains **one** segment, starting from the carried progress its parent
//! left in a checkpoint, and records a new checkpoint so an exploit can copy it:
//!
//! - a **root** trial (no parent) trains segment 0 with a freshly sampled `lr`;
//! - a **fork** child, created when PBT's [`Decision::Fork`](atune_core::scheduler::Decision::Fork) fires for an
//!   underperformer, copies a top performer's checkpoint (its carried progress
//!   *and* segment index) and its `lr` **perturbed** ([`Perturb`]), and trains the
//!   next segment.
//!
//! A lineage root → … → leaf therefore *is* a learning-rate schedule: the `lr`
//! each ancestor used at each segment. PBT's exploit-and-explore drives the
//! surviving lineage's schedule toward the moving optimum, which is exactly what
//! [`run_pbt`] measures and [`PbtReport`] records.
//!
//! # Determinism
//!
//! Everything is a deterministic function of the study seed: the reward is a pure
//! function of `(segment, lr, seed)` (a small, seeded noise term makes it a
//! genuine — reproducible — function of the seed and exercises
//! [`replicate_seed`](atune_core::objective::TrialCtx::replicate_seed)), the
//! sampler and PBT draw only seeded randomness, and the loop runs single-worker
//! (`parallelism(1)`), so the whole population trajectory, the winner and its
//! lineage replay bit-for-bit (`docs/concepts/determinism.md`).

use crate::synthetic;
use atune_core::clock::ManualClock;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::scheduler::{Pbt, Perturb, Scheduler};
use atune_core::space::{Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
use atune_core::study::{Budget, Direction, Study, StudyConfig};
use atune_core::{Error, Result};
use std::cmp;
use std::collections::HashMap;
use std::f64::consts;
use std::sync::{Arc, Mutex};

/// The nonstationary, schedule-dependent synthetic problem.
///
/// The reward for using learning rate `lr` in segment `s` is a downward parabola
/// in `x = log10(lr)` centred on a segment-specific optimum `x_opt(s)` that
/// *decreases* with `s`:
///
/// ```text
/// reward(s, lr) = peak − penalty · (x − x_opt(s))²   + small seeded noise
/// x_opt(s)      = x0 − shift · s                       (high early, low late)
/// ```
///
/// The [`shift`](ScheduleProblem::shift) is deliberately matched to PBT's
/// perturbation granularity (one `×perturb_down` step in `log10`), so a lineage
/// that exploits-and-explores *can* track the moving optimum one segment at a
/// time — the property that makes this a problem PBT solves rather than one no
/// perturbation scale could follow. It is an honest feature of the fixture, not a
/// thumb on the scale: the fixed baseline and random search face the identical
/// reward.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduleProblem {
    /// How many segments (resource intervals) a full run trains through.
    pub segments: u32,
    /// `x_opt(0)`, the optimum `log10(lr)` for the first segment (the highest).
    pub x0: f64,
    /// How far `x_opt` drops per segment (positive — the optimum moves *down*).
    pub shift: f64,
    /// The maximum per-segment reward (attained at `lr == 10^x_opt(s)`).
    pub peak: f64,
    /// The curvature of the per-segment reward parabola in `log10(lr)`.
    pub penalty: f64,
    /// The amplitude of the seeded per-segment noise (RL curves are noisy, and it
    /// makes the reward a genuine function of the seed). Kept well below the
    /// margins the regression test checks.
    pub noise: f64,
    /// The low end of the learning-rate search range.
    pub lr_low: f64,
    /// The high end of the learning-rate search range.
    pub lr_high: f64,
}

impl Default for ScheduleProblem {
    /// The tuned default used in the benchmark (see the module docs).
    fn default() -> Self {
        Self {
            segments: 6,
            x0: -1.0,
            // log10(1/0.5) == 0.30103: one PBT "explore down" (×0.5) step per
            // segment tracks the optimum exactly.
            shift: consts::LN_2 / consts::LN_10, // log10(2)
            peak: 10.0,
            penalty: 8.0,
            noise: 0.15,
            lr_low: 3e-4,
            lr_high: 3e-1,
        }
    }
}

/// The best fixed learning rate on a grid, from [`ScheduleProblem::best_fixed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BestFixed {
    /// The learning rate.
    pub lr: f64,
    /// Its total reward over every segment.
    pub total: f64,
}

impl ScheduleProblem {
    /// The optimal `log10(lr)` for segment `s` — high early, low late.
    #[must_use]
    pub fn x_opt(&self, segment: u32) -> f64 {
        self.x0 - self.shift * f64::from(segment)
    }

    /// The reward earned by training segment `segment` with learning rate `lr`,
    /// under the noise realization keyed by `seed`.
    ///
    /// A pure, total function: the downward parabola in `log10(lr)` plus a small
    /// bounded seeded wobble. Segments at or beyond
    /// [`segments`](ScheduleProblem::segments) earn nothing (the schedule is
    /// over), so a lineage's accumulated reward plateaus at its full-schedule
    /// total.
    #[must_use]
    pub fn segment_reward(&self, segment: u32, lr: f64, seed: u64) -> f64 {
        if segment >= self.segments {
            return 0.0;
        }
        let x = lr.log10();
        let gap = x - self.x_opt(segment);
        self.penalty.mul_add(-(gap * gap), self.peak)
            + self.noise * unit_noise(seed, u64::from(segment))
    }

    /// The total reward a **fixed** learning rate accrues across the whole
    /// schedule, under a single reference `seed`.
    #[must_use]
    pub fn fixed_total(&self, lr: f64, seed: u64) -> f64 {
        (0..self.segments)
            .map(|s| self.segment_reward(s, lr, seed))
            .sum()
    }

    /// The best total any **fixed** learning rate reaches, swept over a dense grid
    /// of `grid` log-spaced values — the strong "best fixed hyperparameter"
    /// baseline PBT must beat.
    #[must_use]
    pub fn best_fixed(&self, grid: u32, seed: u64) -> BestFixed {
        let (x_low, x_high) = (self.lr_low.log10(), self.lr_high.log10());
        let steps = grid.max(2);
        let mut best = BestFixed {
            lr: self.lr_low,
            total: f64::NEG_INFINITY,
        };
        for i in 0..steps {
            let frac = f64::from(i) / f64::from(steps - 1);
            let lr = 10.0_f64.powf((x_high - x_low).mul_add(frac, x_low));
            let total = self.fixed_total(lr, seed);
            if total > best.total {
                best = BestFixed { lr, total };
            }
        }
        best
    }

    /// The total an *ideal* schedule — sitting exactly on `x_opt(s)` at every
    /// segment — reaches: `segments · peak` before noise. The unreachable ceiling
    /// the fixed baseline falls short of and PBT climbs toward.
    #[must_use]
    pub fn ideal_schedule_total(&self, seed: u64) -> f64 {
        (0..self.segments)
            .map(|s| self.segment_reward(s, 10.0_f64.powf(self.x_opt(s)), seed))
            .sum()
    }

    /// The search space a study samples root learning rates from: a single
    /// log-uniform `lr`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the range is degenerate (it never is for a
    /// well-formed problem).
    pub fn space(&self) -> Result<SpaceSchema> {
        SpaceSchema::try_new([ParamSpec::try_new(
            LR,
            Distribution::try_new_with_log_float(self.lr_low, self.lr_high)?,
        )?])
    }
}

/// The learning-rate parameter name the objective suggests and the schedule is
/// read from.
pub const LR: &str = "lr";

// ============================================================ PBT study driver

/// The carried training state a checkpoint reference points at.
///
/// This is the "progress" a PBT exploit copies: how many segments the lineage has
/// trained and the reward it has accumulated. atune stores only the *reference*
/// string (`docs/extending/objective-and-executor.md`); this driver keeps the referenced state
/// in an in-process [`CheckpointStore`], exactly as oniro keeps it in a run
/// directory the reference names.
///
/// `pub(crate)` because the PB2 driver ([`crate::pb2_bench`]) runs the same
/// checkpointed loop ([`run_checkpointed`]) over the same carried state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Carried {
    /// How many segments the lineage has already trained (the next segment index).
    pub(crate) segment: u32,
    /// The reward accumulated across those segments.
    pub(crate) progress: f64,
}

/// The out-of-band store a checkpoint reference resolves to — the stand-in for
/// oniro's run directory.
pub(crate) type CheckpointStore = Arc<Mutex<HashMap<String, Carried>>>;

/// What a population driver passes to [`run_checkpointed`] besides its scheduler:
/// the study name and the checkpoint-store accessors, each of which keeps its
/// driver's own poisoned-lock message.
pub(crate) struct CheckpointedRun {
    /// The study's name.
    pub(crate) study: &'static str,
    /// Reads the carried state a checkpoint reference points at.
    pub(crate) resolve: fn(&CheckpointStore, &str) -> Result<Carried>,
    /// Writes the carried state a checkpoint reference points at.
    pub(crate) store: fn(&CheckpointStore, &str, Carried) -> Result<()>,
}

/// One trial's place in the population, recovered from storage after the run.
#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    /// Per-study trial number.
    pub number: u64,
    /// The learning rate this trial trained its segment with.
    pub lr: f64,
    /// The lineage's accumulated reward after this trial's segment — the value
    /// the study ranks it by.
    pub progress: f64,
    /// The trial this one forked (exploited) from, if any.
    pub parent: Option<u64>,
    /// The lineage depth: how many segments the lineage has trained (1 for a
    /// root).
    pub depth: u32,
}

/// The result of a PBT run over the schedule problem.
#[derive(Debug, Clone, PartialEq)]
pub struct PbtReport {
    /// Every trial, in trial-number order.
    pub members: Vec<Member>,
    /// The best trial's number (highest accumulated reward).
    pub best_number: u64,
    /// The best accumulated reward reached — PBT's headline result.
    pub best_progress: f64,
    /// The best trial's learning rate.
    pub best_lr: f64,
    /// How many trials were forks (exploit-and-explore children).
    pub forks: usize,
    /// The deepest lineage reached (in segments).
    pub max_depth: u32,
    /// The learning-rate **schedule** PBT discovered: the `lr` each ancestor of
    /// the winning trial used, root segment first. Its length is the winner's
    /// depth.
    pub discovered_schedule: Vec<f64>,
}

impl PbtReport {
    /// The winning lineage's chain of trial numbers, root first.
    #[must_use]
    pub fn winning_chain(&self) -> Vec<u64> {
        let by_number: HashMap<u64, &Member> = self.members.iter().map(|m| (m.number, m)).collect();
        let mut chain = vec![self.best_number];
        let mut current = self.best_number;
        while let Some(parent) = by_number.get(&current).and_then(|m| m.parent) {
            chain.push(parent);
            current = parent;
        }
        chain.reverse();
        chain
    }
}

/// Runs single-worker PBT over `problem` for `budget` trials and records the
/// population, the winner and the schedule it discovered.
///
/// The population is the set of concurrent trials the loop drives (one worker, so
/// the trajectory is reproducible). Each trial trains one segment from its
/// parent's carried checkpoint and records its own, so PBT's exploit copies real
/// checkpoint references through the real loop.
///
/// # Errors
///
/// Anything the study loop, storage or the objective reports. A fork is not an
/// error — the loop records it and carries on.
pub fn run_pbt(problem: &ScheduleProblem, pbt: &Pbt, budget: u64, seed: u64) -> Result<PbtReport> {
    run_checkpointed(problem, Arc::new(pbt.clone()), &RUN, budget, seed)
}

/// The single-worker checkpointed population loop both [`run_pbt`] and
/// [`run_pb2`](crate::pb2_bench::run_pb2) drive; only `scheduler` and `run`
/// differ between them, so the two schedulers are compared like with like.
///
/// # Errors
///
/// Anything the study loop, storage or the objective reports.
pub(crate) fn run_checkpointed(
    problem: &ScheduleProblem,
    scheduler: Arc<dyn Scheduler>,
    run: &CheckpointedRun,
    budget: u64,
    seed: u64,
) -> Result<PbtReport> {
    let store: CheckpointStore = Arc::new(Mutex::new(HashMap::new()));
    let config = StudyConfig::new(run.study)
        .with_seed(seed)
        .with_directions([Direction::Maximize])?
        .with_space(problem.space()?);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(scheduler)
        .budget(Budget::new_with_trials(budget))
        .create(config)?;

    let objective_store = Arc::clone(&store);
    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        train_segment(ctx, problem, &objective_store, run)
    })?;

    report_from_study(problem, &study)
}

/// One trial of [`run_checkpointed`]: trains one segment from the parent's carried
/// checkpoint and records its own.
fn train_segment(
    ctx: &mut TrialCtx<'_>,
    problem: &ScheduleProblem,
    store: &CheckpointStore,
    run: &CheckpointedRun,
) -> Result<Outcome> {
    let lr = ctx.suggest_f64(LR, problem.lr_low..=problem.lr_high, Scale::Log)?;

    // Resume the carried progress the parent left in its checkpoint (a fork
    // child receives the parent's reference through `parent_checkpoint`); a
    // root starts fresh.
    let carried = match ctx.parent_checkpoint() {
        Some(reference) => (run.resolve)(store, reference)?,
        None => Carried {
            segment: 0,
            progress: 0.0,
        },
    };

    // Train one segment with this lr, from the carried state.
    let reward = problem.segment_reward(carried.segment, lr, ctx.replicate_seed());
    let advanced = if carried.segment >= problem.segments {
        carried.segment
    } else {
        carried.segment + 1
    };
    let progress = carried.progress + reward;

    // Record this lineage's new checkpoint so a later exploit can copy it,
    // then report at a step equal to the depth so PBT ranks like against like
    // (only lineages that reached the same segment compete).
    let reference = format!("ckpt/{}", ctx.meta().id.get());
    (run.store)(
        store,
        &reference,
        Carried {
            segment: advanced,
            progress,
        },
    )?;
    ctx.record_checkpoint(u64::from(advanced), reference)?;
    ctx.report(u64::from(advanced), &[progress])?;
    Ok(progress.into())
}

/// Reads the population back from storage and assembles the [`PbtReport`].
///
/// `pub(crate)` so the PB2 driver ([`crate::pb2_bench`]) assembles the identical
/// report from a PB2 study — the two share one report shape so the ablation
/// compares like with like.
pub(crate) fn report_from_study(problem: &ScheduleProblem, study: &Study) -> Result<PbtReport> {
    let view = study.view()?;
    // trial number -> (parent number, lr, progress).
    let mut by_number: HashMap<u64, (Option<u64>, f64, f64)> = HashMap::new();
    // trial id -> trial number, for resolving parent ids to numbers.
    let mut id_to_number: HashMap<u64, u64> = HashMap::new();
    for trial in view.all() {
        id_to_number.insert(trial.id.get(), trial.number.get());
    }
    for trial in view.all() {
        let lr = trial
            .params
            .get(LR)
            .and_then(ParamValue::as_f64)
            .unwrap_or(f64::NAN);
        let progress = trial.single_objective_value().unwrap_or(f64::NAN);
        let parent = trial
            .parent
            .and_then(|id| id_to_number.get(&id.get()).copied());
        by_number.insert(trial.number.get(), (parent, lr, progress));
    }

    // Depth = length of the ancestral chain.
    let depth_of = |mut number: u64| -> u32 {
        let mut depth = 1;
        while let Some((Some(parent), _, _)) = by_number.get(&number) {
            depth += 1;
            number = *parent;
        }
        depth
    };

    let mut members: Vec<Member> = by_number
        .iter()
        .map(|(&number, &(parent, lr, progress))| Member {
            number,
            lr,
            progress,
            parent,
            depth: depth_of(number),
        })
        .collect();
    members.sort_by_key(|m| m.number);

    let best = members
        .iter()
        .filter(|m| !m.progress.is_nan())
        .max_by(|a, b| {
            a.progress
                .partial_cmp(&b.progress)
                .unwrap_or(cmp::Ordering::Equal)
                .then(b.number.cmp(&a.number)) // ties: prefer the lower number
        })
        .ok_or_else(|| Error::Sampler("PBT run produced no finished trial".into()))?
        .clone();

    let forks = members.iter().filter(|m| m.parent.is_some()).count();
    let max_depth = members.iter().map(|m| m.depth).max().unwrap_or(0);

    // The discovered schedule: walk the winner's ancestral chain, root first, and
    // read each ancestor's lr.
    let mut schedule = Vec::new();
    let mut current = Some(best.number);
    while let Some(number) = current {
        if let Some(&(parent, lr, _)) = by_number.get(&number) {
            schedule.push(lr);
            current = parent;
        } else {
            current = None;
        }
    }
    schedule.reverse();

    // `problem` is not needed for assembly, but keeping it in the signature keeps
    // the driver's surface uniform with `run_pbt` and future problem-aware
    // reporting.
    let _ = problem;

    Ok(PbtReport {
        members,
        best_number: best.number,
        best_progress: best.progress,
        best_lr: best.lr,
        forks,
        max_depth,
        discovered_schedule: schedule,
    })
}

// ============================================================ random search

/// The best full-schedule total independent **random search** finds at a budget
/// matched to a PBT run of `pbt_budget` trials.
///
/// PBT spent `pbt_budget` single-segment trials; each random schedule costs
/// `segments` of them, so random search evaluates `pbt_budget / segments` full
/// schedules, each a fresh draw of one log-uniform `lr` per segment, and keeps the
/// best total. This is the "independent random search at matched total budget"
/// baseline: it samples schedules blindly where PBT searches them by
/// exploit-and-explore.
#[must_use]
pub fn random_search_best(problem: &ScheduleProblem, pbt_budget: u64, seed: u64) -> f64 {
    let n = (pbt_budget / u64::from(problem.segments)).max(1);
    let (x_low, x_high) = (problem.lr_low.log10(), problem.lr_high.log10());
    let mut best = f64::NEG_INFINITY;
    for schedule in 0..n {
        let mut rng = Splitmix::new(synthetic::splitmix64(
            seed ^ synthetic::splitmix64(schedule.wrapping_add(1)),
        ));
        let noise_seed = rng.next();
        let total: f64 = (0..problem.segments)
            .map(|s| {
                let lr = 10.0_f64.powf((x_high - x_low).mul_add(rng.unit(), x_low));
                problem.segment_reward(s, lr, noise_seed)
            })
            .sum();
        if total > best {
            best = total;
        }
    }
    best
}

// ============================================================ store helpers

/// The PBT driver's study name and checkpoint-store accessors.
const RUN: CheckpointedRun = CheckpointedRun {
    study: "pbt-oracle",
    resolve,
    store: store_checkpoint,
};

/// The message the PBT driver's checkpoint store reports when its lock is poisoned.
const POISONED: &str = "PBT checkpoint store mutex poisoned";

/// Reads the carried state a checkpoint reference points at; a missing reference
/// (never happens in a well-formed run) resolves to a fresh start.
fn resolve(store: &CheckpointStore, reference: &str) -> Result<Carried> {
    resolve_in(store, reference, POISONED)
}

/// Writes the carried state a checkpoint reference points at.
fn store_checkpoint(store: &CheckpointStore, reference: &str, carried: Carried) -> Result<()> {
    store_in(store, reference, carried, POISONED)
}

/// [`resolve`] with the caller's poisoned-lock message, shared with the PB2
/// driver.
pub(crate) fn resolve_in(
    store: &CheckpointStore,
    reference: &str,
    poisoned: &str,
) -> Result<Carried> {
    Ok(store
        .lock()
        .map_err(|_| Error::Storage(poisoned.into()))?
        .get(reference)
        .copied()
        .unwrap_or(Carried {
            segment: 0,
            progress: 0.0,
        }))
}

/// [`store_checkpoint`] with the caller's poisoned-lock message, shared with the
/// PB2 driver.
pub(crate) fn store_in(
    store: &CheckpointStore,
    reference: &str,
    carried: Carried,
    poisoned: &str,
) -> Result<()> {
    store
        .lock()
        .map_err(|_| Error::Storage(poisoned.into()))?
        .insert(reference.to_owned(), carried);
    Ok(())
}

// ============================================================ deterministic RNG

/// A tiny `SplitMix64` PRNG for the random-search baseline — reproducible from a
/// seed, never a study seed (that is
/// [`seed_for`](atune_core::seed::seed_for)'s job).
struct Splitmix(u64);

impl Splitmix {
    /// Seeds the generator.
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next raw `u64`.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        synthetic::splitmix64(self.0)
    }

    /// The next draw in `[0, 1)`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "the top 53 bits form an exact f64 mantissa"
    )]
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / ((1_u64 << 53) as f64)
    }
}

/// A bounded deterministic wobble in `[-1, 1)`, keyed by `(seed, segment)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "only the top 53 bits are taken, which form an exact f64 mantissa"
)]
fn unit_noise(seed: u64, segment: u64) -> f64 {
    let hashed =
        synthetic::splitmix64(seed ^ synthetic::splitmix64(segment.wrapping_add(0x9e37_79b9)));
    let unit = (hashed >> 11) as f64 / ((1_u64 << 53) as f64);
    2.0_f64.mul_add(unit, -1.0)
}

/// Builds the tuned PBT scheduler used over [`ScheduleProblem`].
///
/// Ranks every segment interval (`interval = 1`); a wide exploit fraction so the
/// population deepens through the schedule, an explore that perturbs by the
/// factor-of-two step [`ScheduleProblem::shift`] is matched to.
///
/// # Errors
///
/// [`Error::InvalidSpace`] never (the interval is non-zero).
pub fn tuned_pbt() -> Result<Pbt> {
    Ok(Pbt::try_new(1)?
        .with_bottom_fraction(0.75)
        .with_top_fraction(0.5)
        .with_perturb(Perturb::new_with_factors(0.5, 2.0)))
}

#[cfg(test)]
mod tests {
    use super::ScheduleProblem;
    use std::collections::HashMap;
    use std::sync::atomic::AtomicU32;
    use std::sync::{Arc, Mutex, atomic};
    use std::thread;

    fn poisoned_store() -> super::CheckpointStore {
        let store = Arc::new(Mutex::new(HashMap::new()));
        let poisoner = Arc::clone(&store);
        let joined = thread::spawn(move || {
            let mut map = poisoner.lock().unwrap();
            map.insert(
                "known".to_owned(),
                super::Carried {
                    segment: 7,
                    progress: 3.5,
                },
            );
            panic!("poison checkpoint store");
        })
        .join();
        assert!(joined.is_err());
        assert!(store.is_poisoned());
        store
    }

    #[test]
    fn resolving_a_poisoned_checkpoint_store_does_not_use_a_fresh_start() {
        let store = poisoned_store();
        assert!(matches!(
            super::resolve(&store, "known"),
            Err(super::Error::Storage(message))
                if message == "PBT checkpoint store mutex poisoned"
        ));
    }

    #[test]
    fn storing_a_checkpoint_in_a_poisoned_store_does_not_drop_the_write() {
        let store = poisoned_store();
        let carried = super::Carried {
            segment: 8,
            progress: 5.0,
        };
        assert!(matches!(
            super::store_checkpoint(&store, "next", carried),
            Err(super::Error::Storage(message))
                if message == "PBT checkpoint store mutex poisoned"
        ));
    }

    #[test]
    fn healthy_checkpoint_store_keeps_missing_reference_behavior() {
        let store = Arc::new(Mutex::new(HashMap::new()));
        let fresh = super::Carried {
            segment: 0,
            progress: 0.0,
        };
        let carried = super::Carried {
            segment: 2,
            progress: 6.0,
        };

        assert_eq!(super::resolve(&store, "missing").unwrap(), fresh);
        super::store_checkpoint(&store, "known", carried).unwrap();
        assert_eq!(super::resolve(&store, "known").unwrap(), carried);
    }

    /// The problem is schedule-dependent: the ideal (tracking) schedule strictly
    /// beats the best fixed learning rate.
    #[test]
    fn a_schedule_beats_the_best_fixed_hyperparameter() {
        let problem = ScheduleProblem::default();
        let best_fixed = problem.best_fixed(200, 12345).total;
        let ideal = problem.ideal_schedule_total(12345);
        assert!(
            ideal > best_fixed + 5.0,
            "the schedule optimum ({ideal:.2}) must clear the best fixed ({best_fixed:.2})"
        );
    }

    /// `best_fixed` sweeps the log-spaced grid from `lr_low` to `lr_high` and
    /// returns the grid point with the highest total, with that total.
    #[test]
    fn best_fixed_returns_the_highest_grid_point() {
        let problem = ScheduleProblem {
            segments: 4,
            x0: -2.0,
            shift: 0.0,
            noise: 0.0,
            lr_low: 1e-3,
            lr_high: 1e-1,
            ..ScheduleProblem::default()
        };
        let grid = [1e-3, 1e-2, 1e-1];
        let best = problem.best_fixed(3, 7);
        assert!(
            (best.lr - 1e-2).abs() < 1e-12,
            "the optimum 10^-2 is the middle point, got {}",
            best.lr
        );
        assert_eq!(
            best.total.to_bits(),
            problem.fixed_total(best.lr, 7).to_bits()
        );
        for lr in grid {
            assert!(problem.fixed_total(lr, 7) <= best.total);
        }
        // Off-optimum grids still pick a grid point, here the upper end.
        let skewed = ScheduleProblem {
            x0: -0.5,
            ..problem
        }
        .best_fixed(3, 7);
        assert!((skewed.lr - 1e-1).abs() < 1e-12, "got {}", skewed.lr);
    }

    /// `x_opt` decreases with the segment — high lr early, low lr late.
    #[test]
    fn the_optimum_moves_down() {
        let problem = ScheduleProblem::default();
        for s in 1..problem.segments {
            assert!(problem.x_opt(s) < problem.x_opt(s - 1));
        }
    }

    /// The deepest segment any checkpoint of
    /// `a_lineage_stops_advancing_at_the_last_segment` stored.
    static DEEPEST_STORED: AtomicU32 = AtomicU32::new(0);

    /// [`super::store_checkpoint`] that also records the deepest stored segment.
    fn store_recording_depth(
        store: &super::CheckpointStore,
        reference: &str,
        carried: super::Carried,
    ) -> super::Result<()> {
        DEEPEST_STORED.fetch_max(carried.segment, atomic::Ordering::Relaxed);
        super::store_checkpoint(store, reference, carried)
    }

    /// A lineage that trains past the schedule keeps its segment at
    /// `problem.segments` rather than counting on, so PBT keeps ranking it at
    /// the final step.
    #[test]
    fn a_lineage_stops_advancing_at_the_last_segment() {
        let problem = ScheduleProblem {
            segments: 2,
            ..ScheduleProblem::default()
        };
        let run = super::CheckpointedRun {
            study: "pbt-oracle",
            resolve: super::resolve,
            store: store_recording_depth,
        };
        let pbt = Arc::new(super::tuned_pbt().unwrap());
        let report = super::run_checkpointed(&problem, pbt, &run, 90, 7).unwrap();
        assert!(
            report.max_depth > problem.segments,
            "some lineage must train past the schedule (max depth {})",
            report.max_depth
        );
        assert_eq!(
            DEEPEST_STORED.load(atomic::Ordering::Relaxed),
            problem.segments
        );
    }

    /// A small run so the driver is exercised in the unit suite too; the real
    /// assertions live in `tests/pbt_oracle.rs`.
    #[test]
    fn a_pbt_run_produces_a_report() {
        let problem = ScheduleProblem::default();
        let report = super::run_pbt(&problem, &super::tuned_pbt().unwrap(), 90, 7).unwrap();
        assert_eq!(report.members.len(), 90);
        assert!(report.forks > 0, "PBT must fork");
        let random = super::random_search_best(&problem, 90, 7);
        // Loose bound; the sharp margins are asserted in the regression test.
        assert!(report.best_progress.is_finite());
        assert!(random.is_finite());
    }
}
