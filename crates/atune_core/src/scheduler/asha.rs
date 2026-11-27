//! ASHA — asynchronous successive halving.
//!
//! A trial is evaluated on a geometric ladder of resource levels
//! (`min · η⁰, min · η¹, …`, a [`RungLadder`]). Each time it *reaches* a rung it
//! is either **promoted** — allowed to continue toward the next rung — or
//! **pruned**, according to one rule: a trial is promoted iff its value at the
//! rung is in the top `1/η` of the values of every trial that has reached that
//! rung so far. "So far" is the *asynchronous* part: the decision uses whatever
//! has filled the rung by the time this trial reaches it, never waiting for a
//! full bracket to complete.
//!
//! Fidelity is the study's declared
//! [`ResourceUnit`](crate::study::ResourceUnit) — env-steps by default — so a
//! rung means what an RL practitioner expects it to mean.
// Design provenance:
// the scheduler seam — `docs/extending/scheduler.md`;
// the pruned-adopts-last-intermediate rule — `docs/concepts/study-and-trial.md`.

use super::api::{Decision, FanReportMode, Scheduler, SchedulerState};
use super::rung::{self, RungLadder, RungTable};
use crate::direction::Direction;
use crate::error::Result;
use crate::id::TrialNumber;
use crate::trial::TrialMeta;
use crate::view::StudyView;

/// The default reduction factor `η`: keep the top third at each rung.
pub const DEFAULT_REDUCTION_FACTOR: u32 = 3;

/// The asynchronous successive-halving pruner.
///
/// # The promotion rule, precisely
///
/// On a report at `step`:
///
/// 1. If `step` is not **exactly** a rung resource level, the trial has not just
///    reached a rung — [`Decision::Continue`]. (Deciding only at exact rung
///    steps is what lets the value being judged, and every competitor's value,
///    be the value *at that resource*; a trial whose cadence never lands on a
///    rung is not compared there, so the trial cannot be wrongly pruned.)
/// 2. Otherwise gather the values of every trial that reached this rung — from
///    the typed [`StudyView`], not a side-table — and apply
///    [`is_promotable`](crate::scheduler::is_promotable): promoted iff in the top `1/η`,
///    with the first `η − 1` arrivals promoted optimistically so a rung baseline
///    can form. Promote → [`Decision::Continue`]; otherwise [`Decision::Prune`].
///
/// A trial pruned at a rung keeps its value there as its objective value (the
/// pruned-adopts-last-intermediate rule — [why a pruning example's curve
/// falls](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/)), which
/// is exactly what makes the rung comparison for *later* trials sound.
///
/// # Multi-objective
///
/// Successive halving ranks a single objective, so a multi-objective study is
/// never pruned (returns [`Decision::Continue`]) rather than compare one
/// dimension and risk pruning a Pareto-optimal trial.
///
/// # Determinism
///
/// The decision is a pure function of the ask-time [`StudyView`], so it depends
/// on which trials had filled the rung when this one was asked — completion-order
/// dependent under parallelism. An ASHA-scheduled study is therefore
/// **replayable, not pre-determined** ([where determinism
/// stops](https://andrejorsula.github.io/atune/latest/concepts/determinism/)); under a
/// single worker with a fixed seed the pruning is fully reproducible.
///
/// # Where the rung table lives
///
/// Nowhere persistent. Optuna records rung membership as `system_attrs` strings;
/// `atune` derives it from the [`StudyView`]'s typed intermediate reports on each
/// call. The typed shape it
/// takes when a caller wants to store or inspect it is [`RungTable`], available
/// through [`rung_table`](AshaPruner::rung_table) and round-trippable through a
/// [`StateBlob`](crate::storage::StateBlob) on
/// [`Scope::Scheduler`](crate::storage::Scope::Scheduler) — typed state, never
/// attr-string hacks. Because the decision needs
/// no persisted state, [`state`](Scheduler::state) returns `None`.
///
/// ```
/// use atune_core::scheduler::AshaPruner;
///
/// // Rungs at 1, 3, 9 env-steps (η = 3), finishing at 27.
/// let asha = AshaPruner::try_new(1, 27, 3)?;
/// assert_eq!(asha.ladder().rungs(), [1, 3, 9]);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct AshaPruner {
    /// The resource ladder; shared with the reusable rung core.
    ladder: RungLadder,
    /// Objective dimension used for the rung comparison.
    obj: usize,
}

impl AshaPruner {
    /// Builds an ASHA pruner over the ladder
    /// `(min_resource, max_resource, reduction_factor)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) for a nonsense
    /// ladder — see [`RungLadder::try_new`].
    pub fn try_new(min_resource: u64, max_resource: u64, reduction_factor: u32) -> Result<Self> {
        Ok(Self {
            ladder: RungLadder::try_new(min_resource, max_resource, reduction_factor)?,
            obj: 0,
        })
    }

    /// Builds an ASHA pruner with the [default reduction
    /// factor](DEFAULT_REDUCTION_FACTOR).
    ///
    /// # Errors
    ///
    /// As [`try_new`](AshaPruner::try_new).
    pub fn try_new_with_default_eta(min_resource: u64, max_resource: u64) -> Result<Self> {
        Self::try_new(min_resource, max_resource, DEFAULT_REDUCTION_FACTOR)
    }

    /// Builds an ASHA pruner from an already-constructed ladder.
    #[must_use]
    pub const fn new_with_ladder(ladder: RungLadder) -> Self {
        Self { ladder, obj: 0 }
    }

    /// Selects the objective dimension used for comparison (default `0`).
    #[must_use]
    pub const fn with_objective(mut self, obj: usize) -> Self {
        self.obj = obj;
        self
    }

    /// The resource ladder where this pruner compares trial values.
    #[must_use]
    pub const fn ladder(&self) -> &RungLadder {
        &self.ladder
    }

    /// The typed rung table derived from `view` — the occupants of every rung.
    ///
    /// The [`Scope::Scheduler`](crate::storage::Scope::Scheduler) state shape the
    /// design mandates, built on demand rather than persisted: it round-trips
    /// through a [`StateBlob`](crate::storage::StateBlob) and is handy for a
    /// dashboard, a test, or DEHB.
    #[must_use]
    pub fn rung_table(&self, view: &StudyView) -> RungTable {
        RungTable::build(view, &self.ladder, self.obj, |_| true)
    }

    /// The promotion decision for `value` reported at `step`.
    ///
    /// Split out of [`on_report`](Scheduler::on_report) so it is testable without
    /// the loop.
    fn decide(&self, view: &StudyView, reporter: TrialNumber, step: u64, value: f64) -> Decision {
        let [direction] = view.directions() else {
            return Decision::Continue; // multi-objective: nothing to rank by
        };
        let Some(rung) = self.ladder.rung_at_step(step) else {
            return Decision::Continue; // not at a rung
        };
        let Some(resource) = self.ladder.resource_at(rung) else {
            return Decision::Continue;
        };
        self.decide_in_bracket(view, resource, reporter, value, *direction, |_| true)
    }

    /// The promotion decision within one bracket, shared with
    /// [`HyperbandPruner`](super::HyperbandPruner).
    ///
    /// `in_bracket` filters the rung's occupants to the trials Hyperband placed
    /// in the same bracket; a plain ASHA passes `|_| true`.
    pub(crate) fn decide_in_bracket(
        &self,
        view: &StudyView,
        resource: u64,
        reporter: TrialNumber,
        value: f64,
        direction: Direction,
        in_bracket: impl Fn(TrialNumber) -> bool,
    ) -> Decision {
        // A resumed reporter can already sit in the ask-time view with an
        // earlier value at this rung; it never competes against itself.
        let mut competing = rung::competitors_at_rung(view, resource, self.obj, |number| {
            number != reporter && in_bracket(number)
        });
        // Add the reporter's current value: the rule ranks it among the
        // occupants.
        competing.push(value);
        if rung::is_promotable(&competing, value, direction, self.ladder.reduction_factor()) {
            Decision::Continue
        } else {
            Decision::Prune
        }
    }
}

impl From<RungLadder> for AshaPruner {
    fn from(ladder: RungLadder) -> Self {
        Self::new_with_ladder(ladder)
    }
}

impl Scheduler for AshaPruner {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    /// Promotes or prunes at each rung; see the [type docs](AshaPruner).
    ///
    /// # Errors
    ///
    /// Never — the decision is total.
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        let Some(&value) = values.get(self.obj) else {
            return Ok(Decision::Continue);
        };
        Ok(self.decide(study, trial.number, step, value))
    }

    /// `None`: the rung table is derived from the [`StudyView`], not persisted
    /// (see the [type docs](AshaPruner#where-the-rung-table-lives)).
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::{AshaPruner, Decision, Scheduler};
    use crate::direction::Direction;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState};
    use crate::view::StudyView;

    const STUDY: StudyId = StudyId::new(1);

    fn view(direction: Direction) -> StudyView {
        StudyView::new(STUDY, vec![direction], None)
    }

    fn occupant(number: u64, curve: &[(u64, f64)]) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(100 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Complete;
        trial.intermediates = curve
            .iter()
            .map(|&(s, v)| Intermediate {
                step: s,
                values: vec![v],
            })
            .collect();
        trial
    }

    fn meta() -> TrialMeta {
        TrialMeta::new_with_study_seed(TrialId::new(9), TrialNumber::new(9), 0)
    }

    /// A trial in the top 1/η at a hand-constructed rung is promoted; one below
    /// it is pruned.
    #[test]
    fn promotes_the_top_fraction_and_prunes_the_rest_at_a_rung() {
        let asha = AshaPruner::try_new(1, 27, 3).unwrap(); // rungs 1, 3, 9
        let mut v = view(Direction::Minimize);
        // Five trials that reached rung 3 with values 10..50.
        for (n, value) in [10.0, 20.0, 30.0, 40.0, 50.0].into_iter().enumerate() {
            v.upsert(occupant(n as u64, &[(1, value), (3, value)]));
        }
        // A candidate reporting at rung 3 (step 3). With it, n = 6, promoted = 2.
        assert_eq!(
            asha.on_report(&v, &meta(), 3, &[5.0]).unwrap(),
            Decision::Continue,
            "top of the rung"
        );
        assert_eq!(
            asha.on_report(&v, &meta(), 3, &[45.0]).unwrap(),
            Decision::Prune,
            "bottom of the rung"
        );
        // Between rungs: no comparison is made.
        assert_eq!(
            asha.on_report(&v, &meta(), 5, &[999.0]).unwrap(),
            Decision::Continue
        );
        // At the finish line (27): not a rung, so the trial completes.
        assert_eq!(
            asha.on_report(&v, &meta(), 27, &[999.0]).unwrap(),
            Decision::Continue
        );
    }

    /// a resumed reporter already present in the ask-time view is removed
    /// from its own competitor set before its current report is ranked.
    #[test]
    fn reporter_already_in_view_is_not_counted_twice() {
        let asha = AshaPruner::try_new(1, 9, 2).unwrap();
        let mut v = view(Direction::Minimize);
        // The reporter's earlier value remains in the view on a repeated rung
        // report. Counting it alongside the current value changes the promotion
        // threshold and incorrectly promotes value 2.
        v.upsert(occupant(9, &[(1, 3.0)]));
        v.upsert(occupant(10, &[(1, 1.0)]));
        v.upsert(occupant(11, &[(1, 3.0)]));
        assert_eq!(
            asha.on_report(&v, &meta(), 1, &[2.0]).unwrap(),
            Decision::Prune
        );
    }

    #[test]
    fn the_first_trials_at_a_rung_are_promoted() {
        let asha = AshaPruner::try_new(1, 27, 3).unwrap();
        // Empty history, one trial: promoted (optimistic bootstrap), not a panic.
        assert_eq!(
            asha.on_report(&view(Direction::Minimize), &meta(), 1, &[0.5])
                .unwrap(),
            Decision::Continue
        );
    }

    #[test]
    fn a_diverged_trial_is_pruned_at_a_rung() {
        let asha = AshaPruner::try_new(1, 27, 3).unwrap();
        let mut v = view(Direction::Minimize);
        for (n, value) in [1.0, 2.0, 3.0, 4.0, 5.0].into_iter().enumerate() {
            v.upsert(occupant(n as u64, &[(1, value), (3, value)]));
        }
        assert_eq!(
            asha.on_report(&v, &meta(), 3, &[f64::NAN]).unwrap(),
            Decision::Prune
        );
    }

    #[test]
    fn maximize_promotes_the_high_values() {
        let asha = AshaPruner::try_new(1, 27, 3).unwrap();
        let mut v = view(Direction::Maximize);
        for (n, value) in [10.0, 20.0, 30.0, 40.0, 50.0].into_iter().enumerate() {
            v.upsert(occupant(n as u64, &[(1, value), (3, value)]));
        }
        assert_eq!(
            asha.on_report(&v, &meta(), 3, &[55.0]).unwrap(),
            Decision::Continue
        );
        assert_eq!(
            asha.on_report(&v, &meta(), 3, &[15.0]).unwrap(),
            Decision::Prune
        );
    }

    #[test]
    fn multi_objective_studies_are_never_pruned() {
        let asha = AshaPruner::try_new(1, 27, 3).unwrap();
        let mut v = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
        for n in 0..5 {
            let mut t = occupant(n, &[(3, 0.0)]);
            t.intermediates = vec![Intermediate {
                step: 3,
                values: vec![9.0, 9.0],
            }];
            v.upsert(t);
        }
        assert_eq!(
            asha.on_report(&v, &meta(), 3, &[100.0, 100.0]).unwrap(),
            Decision::Continue
        );
    }

    #[test]
    fn a_single_fidelity_ladder_never_prunes_and_has_no_state() {
        let asha = AshaPruner::try_new(5, 5, 3).unwrap(); // no rungs
        assert!(asha.ladder().is_empty());
        assert_eq!(
            asha.on_report(&view(Direction::Minimize), &meta(), 5, &[1.0])
                .unwrap(),
            Decision::Continue
        );
        assert!(asha.state().unwrap().is_none());
    }

    #[test]
    fn rung_table_reads_the_view() {
        let asha = AshaPruner::try_new(1, 27, 3).unwrap();
        let mut v = view(Direction::Minimize);
        v.upsert(occupant(0, &[(1, 0.5), (3, 0.4), (9, 0.3)]));
        v.upsert(occupant(1, &[(1, 0.7), (3, 0.6)]));
        let table = asha.rung_table(&v);
        let [first, _, third] = table.rungs.as_slice() else {
            panic!("expected three rungs");
        };
        assert_eq!(first.values, [0.5, 0.7]);
        assert_eq!(third.values, [0.3]);
    }

    // ---- end to end through the real study loop ---------------------------

    use crate::clock::ManualClock;
    use crate::error;
    use crate::objective::{Outcome, TrialCtx};
    use crate::space::{ParamValue, Scale};
    use crate::study::{Budget, Study, StudyConfig};
    use std::sync::Arc;

    /// Runs a fixed, scheduled study sequentially and returns, per trial number,
    /// its final state and objective value.
    fn run_scheduled(seed: u64) -> Vec<(u64, TrialState, Option<f64>)> {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()))
            .budget(Budget::new_with_trials(30))
            .create(StudyConfig::new("asha-e2e").with_seed(seed))
            .unwrap();

        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> error::Result<Outcome> {
                let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                // A flat curve at the sampled value, reported at the rung steps.
                // `?` propagates the prune so the loop records it authoritatively.
                for step in [1_u64, 3, 9] {
                    ctx.report(step, &[x])?;
                }
                Ok(x.into())
            })
            .unwrap();

        let view = study.view().unwrap();
        view.all()
            .map(|t| (t.number.get(), t.state, t.single_objective_value()))
            .collect()
    }

    /// End to end: a real ASHA prune flows through the loop, the trial ends
    /// `Pruned`, and it adopts its last intermediate value as its objective — the
    /// rule successive halving depends on.
    #[test]
    fn asha_prunes_through_the_loop_and_adopts_the_last_intermediate() {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()))
            .budget(Budget::new_with_trials(30))
            .create(StudyConfig::new("asha-adopt").with_seed(7))
            .unwrap();
        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> error::Result<Outcome> {
                let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                for step in [1_u64, 3, 9] {
                    ctx.report(step, &[x])?;
                }
                Ok(x.into())
            })
            .unwrap();

        let view = study.view().unwrap();
        let pruned: Vec<_> = view
            .all()
            .filter(|t| t.state == TrialState::Pruned)
            .collect();
        assert!(
            !pruned.is_empty(),
            "ASHA should prune weak trials over 30 trials"
        );
        for trial in pruned {
            // The pruned trial wrote no `values`; its objective is the last
            // intermediate, which for the flat curve equals its sampled `x`.
            assert_eq!(trial.values, None, "a pruned trial writes no second value");
            let x = trial
                .params
                .get("x")
                .and_then(ParamValue::as_f64)
                .expect("the trial sampled an f64 x");
            assert_eq!(
                trial.single_objective_value(),
                Some(x),
                "pruned trial {} must adopt its last intermediate",
                trial.number.get()
            );
        }
    }

    /// Single-worker determinism: the same seed and (sequential) completion order
    /// prune exactly the same trials.
    #[test]
    fn asha_pruning_is_deterministic_single_worker() {
        let first = run_scheduled(123);
        let second = run_scheduled(123);
        assert_eq!(
            first, second,
            "same seed, same completion order, same pruning"
        );

        // And a real prune actually happened.
        assert!(
            first
                .iter()
                .any(|(_, state, _)| *state == TrialState::Pruned),
            "the scheduled study pruned at least one trial"
        );
    }
}
