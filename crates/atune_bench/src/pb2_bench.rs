//! The PB2 oracle's driver: prove [`Pb2`] — the
//! time-varying **GP-bandit** variant of PBT — beats a **random-perturbation** PBT
//! on a non-stationary problem where modelling `(time, hyperparameter) →
//! improvement` genuinely pays.
//!
//! This is the sibling of [`pbt_bench`](crate::pbt_bench): it drives the **real
//! study loop** with the real `Pb2` scheduler over the same
//! [`ScheduleProblem`] — the
//! [`Fork`](atune_core::scheduler::Decision::Fork) path, the
//! checkpoint-reference hand-off and the recorded lineage all exercised
//! end-to-end — and reuses the identical [`PbtReport`]
//! so the two schedulers are compared like with like.
//!
//! # Why the win is the GP-bandit's, not the population machinery's
//!
//! PBT tracks a moving optimum by a **blind** perturbation (a coin-flipped
//! multiplicative step) plus selection: half its explores go the wrong way and are
//! culled. PB2 replaces that coin with the perturbation that **maximizes a
//! time-varying GP-UCB** — it fits a GP to the population's `(t, θ) → improvement`
//! history and moves *toward* the modelled current optimum every time. On a
//! non-stationary problem the time-aware model tracks the drift with far fewer
//! wasted evaluations, so at a matched budget PB2 reaches a higher total.
//!
//! The **regression-bite** the oracle rests on: run PB2 with its GP-UCB explore
//! step turned **off** ([`Pb2::with_gp_exploit`]`(false)`) and it *is* PBT's
//! population machinery driven by a blind local perturbation — the win must
//! collapse. It does (see `tests/pb2_oracle.rs`), which is what proves the win is
//! the GP-bandit's doing rather than the fork/checkpoint plumbing's.
//!
//! # Determinism
//!
//! Single-worker with a fixed seed, so the whole population trajectory, the winner
//! and its lineage replay bit-for-bit on a given platform
//!; the reward path uses `libm` transcendentals
//! (`log10`/`powf`), so the *headline margins* are asserted with tolerance, not as
//! exact goldens — the same stance [`pbt_bench`](crate::pbt_bench) takes.

use crate::pbt_bench::{LR, PbtReport, ScheduleProblem, report_from_study};
use atune::scheduler::Pb2;
use atune_core::Result;
use atune_core::clock::ManualClock;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::study::{Budget, Direction, Study, StudyConfig};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The carried training state a checkpoint reference points at (segment index +
/// accumulated reward) — the "progress" a PB2 exploit copies. Mirrors
/// [`pbt_bench`](crate::pbt_bench)'s private `Carried`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Carried {
    /// How many segments the lineage has already trained.
    segment: u32,
    /// The reward accumulated across those segments.
    progress: f64,
}

/// The out-of-band store a checkpoint reference resolves to (oniro's run directory
/// stand-in).
type CheckpointStore = Arc<Mutex<HashMap<String, Carried>>>;

/// Runs single-worker PB2 over `problem` for `budget` trials and assembles the
/// same [`PbtReport`] the PBT driver does.
///
/// Each trial trains one segment from its parent's carried checkpoint and records
/// its own, so PB2's GP-UCB exploit copies real checkpoint references through the
/// real loop, exactly as the PBT driver does — the only difference between the two
/// runs is the scheduler.
///
/// # Errors
///
/// Anything the study loop, storage or the objective reports.
pub fn run_pb2(problem: &ScheduleProblem, pb2: &Pb2, budget: u64, seed: u64) -> Result<PbtReport> {
    let store: CheckpointStore = Arc::new(Mutex::new(HashMap::new()));
    let config = StudyConfig::new("pb2-oracle")
        .with_seed(seed)
        .with_directions([Direction::Maximize])?
        .with_space(problem.space()?);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(pb2.clone()))
        .budget(Budget::trials(budget))
        .create(config)?;

    let objective_store = Arc::clone(&store);
    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let lr = ctx.suggest_f64(
            LR,
            problem.lr_low..=problem.lr_high,
            atune_core::space::Scale::Log,
        )?;

        let carried = match ctx.parent_checkpoint() {
            Some(reference) => resolve(&objective_store, reference),
            None => Carried {
                segment: 0,
                progress: 0.0,
            },
        };

        let reward = problem.segment_reward(carried.segment, lr, ctx.replicate_seed());
        let advanced = if carried.segment >= problem.segments {
            carried.segment
        } else {
            carried.segment + 1
        };
        let progress = carried.progress + reward;

        let reference = format!("ckpt/{}", ctx.meta().id.get());
        store_checkpoint(
            &objective_store,
            &reference,
            Carried {
                segment: advanced,
                progress,
            },
        );
        ctx.record_checkpoint(u64::from(advanced), reference)?;
        ctx.report(u64::from(advanced), &[progress])?;
        Ok(progress.into())
    })?;

    report_from_study(problem, &study)
}

/// Reads the carried state a checkpoint reference points at.
fn resolve(store: &CheckpointStore, reference: &str) -> Carried {
    store
        .lock()
        .ok()
        .and_then(|map| map.get(reference).copied())
        .unwrap_or(Carried {
            segment: 0,
            progress: 0.0,
        })
}

/// Writes the carried state a checkpoint reference points at.
fn store_checkpoint(store: &CheckpointStore, reference: &str, carried: Carried) {
    if let Ok(mut map) = store.lock() {
        map.insert(reference.to_owned(), carried);
    }
}

/// The **fast-drift** non-stationary problem the ablation runs on — the regime
/// where PB2's time-awareness genuinely pays.
///
/// It is [`ScheduleProblem`] with the optimum
/// drifting **faster** than PBT's blind perturbation step can comfortably chase
/// (`shift ≈ 1.5×` the default), over more segments (`8`) and with a **sharper**
/// per-segment parabola (`penalty = 16`), so that missing the moving optimum costs
/// more. On this problem a directed GP that places the next hyperparameter
/// continuously toward the modelled optimum beats a coin-flipped local step; on the
/// *slow*-drift default problem the two are indistinguishable (time-awareness buys
/// nothing when the optimum barely moves), which is the honest boundary of the
/// claim (measured — see `tests/pb2_oracle.rs`).
#[must_use]
pub fn drift_problem() -> ScheduleProblem {
    let default = ScheduleProblem::default();
    ScheduleProblem {
        segments: 8,
        x0: -0.7,
        shift: default.shift * 1.5,
        penalty: 16.0,
        ..default
    }
}

/// The tuned PB2 scheduler the oracle uses over [`drift_problem`].
///
/// Ranks every segment (`interval = 1`), a wide exploit fraction so the population
/// deepens through the schedule (matched to `tuned_pbt`), a fixed UCB weight
/// `β = 2` (measured best over `{0.5, 1, 2}` on the drift problem — a little more
/// exploration than PB2's default `√(c₁·ln(c₂·N))` schedule, which pays on a fast
/// drift), and the GP-UCB explore step on.
///
/// # Errors
///
/// [`atune_core::Error::InvalidSpace`] never (the interval is non-zero).
pub fn tuned_pb2() -> Result<Pb2> {
    Ok(Pb2::new(1)?
        .with_bottom_fraction(0.75)
        .with_top_fraction(0.5)
        .with_beta(2.0))
}

/// The **control arm**: the tuned PB2 with its GP-UCB explore step turned off, so
/// every exploit uses a blind random perturbation — PBT's population machinery
/// without the bandit. The regression-bite compares against this.
///
/// # Errors
///
/// [`atune_core::Error::InvalidSpace`] never.
pub fn control_pb2() -> Result<Pb2> {
    Ok(tuned_pb2()?.with_gp_exploit(false))
}

/// The mean best-progress of PB2 over `seeds`, and the mean of its
/// GP-off control arm — the two arms of the ablation over one sweep.
///
/// Returns `(gp_mean, control_mean, gp_wins)` where `gp_wins` is the number of
/// seeds on which the GP arm strictly beat the control.
///
/// # Errors
///
/// Anything a run reports.
#[allow(
    clippy::cast_precision_loss,
    reason = "the seed count is tiny and exact in f64"
)]
pub fn ablation_means(
    problem: &ScheduleProblem,
    budget: u64,
    seeds: u64,
) -> Result<(f64, f64, u64)> {
    let gp = tuned_pb2()?;
    let control = control_pb2()?;
    let (mut gp_sum, mut control_sum, mut gp_wins) = (0.0, 0.0, 0_u64);
    for seed in 1..=seeds {
        let g = run_pb2(problem, &gp, budget, seed)?.best_progress;
        let c = run_pb2(problem, &control, budget, seed)?.best_progress;
        gp_sum += g;
        control_sum += c;
        if g > c {
            gp_wins += 1;
        }
    }
    let n = seeds.max(1) as f64;
    Ok((gp_sum / n, control_sum / n, gp_wins))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "unit tests may panic and compare exact constants"
)]
mod tests {
    use super::{control_pb2, run_pb2, tuned_pb2};
    use crate::pbt_bench::ScheduleProblem;

    /// A smoke run so the driver is exercised in the unit suite; the sharp margins
    /// live in `tests/pb2_oracle.rs`.
    #[test]
    fn a_pb2_run_produces_a_report() {
        let problem = ScheduleProblem::default();
        let report = run_pb2(&problem, &tuned_pb2().unwrap(), 90, 7).unwrap();
        assert_eq!(report.members.len(), 90);
        assert!(report.forks > 0, "PB2 must fork");
        assert!(report.best_progress.is_finite());
        // The control arm runs too.
        let control = run_pb2(&problem, &control_pb2().unwrap(), 90, 7).unwrap();
        assert!(control.best_progress.is_finite());
    }
}
