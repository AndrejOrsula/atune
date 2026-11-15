//! The PB2 oracle's driver.
//!
//! It proves [`Pb2`] — the time-varying **GP-bandit** variant of PBT — beats a
//! **random-perturbation** PBT on a non-stationary problem where modelling
//! `(time, hyperparameter) → improvement` genuinely pays.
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
//! step turned **off** (<code>[Pb2::with_gp_exploit]\(false)</code>) and it *is* PBT's
//! population machinery driven by a blind local perturbation — the win must
//! collapse. It does (see `tests/pb2_oracle.rs`), which is what proves the win is
//! the GP-bandit's doing rather than the fork/checkpoint plumbing's.
//!
//! # Determinism
//!
//! Single-worker with a fixed seed, so the whole population trajectory, the
//! winner and its lineage replay bit-for-bit on a given platform
//! (`docs/concepts/determinism.md`). The reward path uses `libm`
//! transcendentals (`log10`/`powf`), so the *headline margins* are asserted with
//! tolerance, not as exact goldens — the same stance
//! [`pbt_bench`](crate::pbt_bench) takes.

use crate::pbt_bench::{
    Carried, CheckpointStore, CheckpointedRun, PbtReport, ScheduleProblem, resolve_in,
    run_checkpointed, store_in,
};
use atune::scheduler::Pb2;
use atune_core::Result;
use std::sync::Arc;

/// The message the PB2 driver's checkpoint store reports when its lock is
/// poisoned.
const POISONED: &str = "PB2 checkpoint store lock poisoned";

/// Runs single-worker PB2 over `problem` for `budget` trials and assembles the
/// same [`PbtReport`] the PBT driver does.
///
/// Each trial trains one segment from its parent's carried checkpoint and records
/// its own, so PB2's GP-UCB exploit copies real checkpoint references through the
/// real loop, exactly as the PBT driver does — the two share one loop
/// (`pbt_bench::run_checkpointed`), so the only difference between the two runs is the
/// scheduler.
///
/// # Errors
///
/// Anything the study loop, storage or the objective reports.
pub fn run_pb2(problem: &ScheduleProblem, pb2: &Pb2, budget: u64, seed: u64) -> Result<PbtReport> {
    run_checkpointed(problem, Arc::new(pb2.clone()), &RUN, budget, seed)
}

/// The PB2 driver's study name and checkpoint-store accessors.
const RUN: CheckpointedRun = CheckpointedRun {
    study: "pb2-oracle",
    resolve,
    store: store_checkpoint,
};

/// Reads the carried state a checkpoint reference points at.
fn resolve(store: &CheckpointStore, reference: &str) -> Result<Carried> {
    resolve_in(store, reference, POISONED)
}

/// Writes the carried state a checkpoint reference points at.
fn store_checkpoint(store: &CheckpointStore, reference: &str, carried: Carried) -> Result<()> {
    store_in(store, reference, carried, POISONED)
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
    Ok(Pb2::try_new(1)?
        .with_bottom_fraction(0.75)
        .with_top_fraction(0.5)
        .with_beta(2.0))
}

/// The **control arm**: the tuned PB2 with its GP-UCB explore step turned off.
///
/// Every exploit uses a blind random perturbation — PBT's population machinery
/// without the bandit. The regression-bite compares against this.
///
/// # Errors
///
/// [`atune_core::Error::InvalidSpace`] never.
pub fn control_pb2() -> Result<Pb2> {
    Ok(tuned_pb2()?.with_gp_exploit(false))
}

#[cfg(test)]
mod tests {

    use crate::pbt_bench::ScheduleProblem;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[test]
    fn checkpoint_helpers_reject_poisoned_store() {
        let store = Arc::new(Mutex::new(HashMap::new()));
        let poisoner = Arc::clone(&store);
        let result = thread::spawn(move || {
            let _guard = poisoner.lock().unwrap();
            panic!("poison checkpoint store");
        })
        .join();
        assert!(result.is_err());
        assert!(store.is_poisoned());

        let state = super::Carried {
            segment: 7,
            progress: 3.5,
        };
        assert!(matches!(
            super::resolve(&store, "known"),
            Err(atune_core::Error::Storage(message))
                if message == "PB2 checkpoint store lock poisoned"
        ));
        assert!(matches!(
            super::store_checkpoint(&store, "new", state),
            Err(atune_core::Error::Storage(message))
                if message == "PB2 checkpoint store lock poisoned"
        ));
    }

    #[test]
    fn checkpoint_helpers_keep_healthy_store_behavior() {
        let store = Arc::new(Mutex::new(HashMap::new()));
        let initial = super::Carried {
            segment: 0,
            progress: 0.0,
        };
        assert_eq!(super::resolve(&store, "missing").unwrap(), initial);

        let carried = super::Carried {
            segment: 4,
            progress: 2.25,
        };
        super::store_checkpoint(&store, "known", carried).unwrap();
        assert_eq!(super::resolve(&store, "known").unwrap(), carried);
    }

    /// A smoke run so the driver is exercised in the unit suite; the sharp margins
    /// live in `tests/pb2_oracle.rs`.
    #[test]
    fn a_pb2_run_produces_a_report() {
        let problem = ScheduleProblem::default();
        let report = super::run_pb2(&problem, &super::tuned_pb2().unwrap(), 90, 7).unwrap();
        assert_eq!(report.members.len(), 90);
        assert!(report.forks > 0, "PB2 must fork");
        assert!(report.best_progress.is_finite());
        // The control arm runs too.
        let control = super::run_pb2(&problem, &super::control_pb2().unwrap(), 90, 7).unwrap();
        assert!(control.best_progress.is_finite());
    }
}
