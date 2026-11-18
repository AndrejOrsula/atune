//! Hyperband — several ASHA brackets, trading exploration for exploitation.
//!
//! Hyperband runs `n` [`AshaPruner`] brackets side by side. Each bracket starts
//! its ladder at a *different* minimum resource: bracket `s` starts at
//! `min · ηˢ` and runs to the same maximum, so low brackets prune aggressively
//! from a tiny budget (more exploration) and high brackets barely prune at all
//! (more exploitation of the survivors). A trial is assigned to a bracket
//! **deterministically and without any shared state** by
//! `crc32(study, trial) mod n_brackets`, and it
//! only ever competes against the other trials in its own bracket.
// Design provenance:
// the scheduler seam and the bracket rule — `docs/extending/scheduler.md`.

use super::api::{Decision, FanReportMode, Scheduler, SchedulerState};
use super::asha::AshaPruner;
use super::rung::{self, RungLadder};
use crate::error::Result;
use crate::id::TrialNumber;
use crate::trial::TrialMeta;
use crate::view::StudyView;

/// Asynchronous Hyperband: a fan of [`AshaPruner`] brackets over one ladder.
///
/// # The bracket schedule
///
/// From `(min_resource, max_resource, reduction_factor η)` the number of
/// brackets is `s_max + 1`, where `s_max = floor(log_η(max / min))` is the most
/// aggressive bracket whose first rung still fits under the maximum. Bracket `s`
/// is an [`AshaPruner`] over the sub-ladder starting at `min · ηˢ`:
///
/// | Bracket `s` | First rung | Character |
/// |---|---|---|
/// | `0` | `min` | most rungs — aggressive early stopping, exploration |
/// | … | `min · ηˢ` | fewer rungs |
/// | `s_max` | `min · η^{s_max}` | one rung near the top — little pruning, exploitation |
///
/// # Bracket assignment
///
/// <code>[`bracket_of`](crate::scheduler::bracket_of)\(study, trial_number, n_brackets)</code> —
/// `crc32(study ‖ trial_number) mod n_brackets`. It is a pure function of
/// identifiers every worker already has, so no bracket-assignment table is
/// shared or persisted: two processes place the same trial in the same bracket
/// by computing it, never by coordinating.
///
/// # Promotion within a bracket
///
/// Identical to [`AshaPruner`], with the rung's occupants filtered to the trials
/// in the *same* bracket (each trial's bracket is recomputed with the same pure
/// function). A multi-objective study is never pruned; NaN at a rung is pruned.
///
/// # Determinism
///
/// Bracket assignment is pre-determined (a pure function of `(study, number)`),
/// but the promotion decision, like [`AshaPruner`]'s, reads the ask-time
/// [`StudyView`] and so depends on which same-bracket trials had filled the rung
/// — replayable, not pre-determined, under parallelism ([where determinism
/// stops](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
/// Single-worker with a fixed seed is fully reproducible.
///
/// ```
/// use atune_core::scheduler::HyperbandPruner;
///
/// // η = 3, from 1 to 27: brackets start at 1, 3, 9, 27 -> 4 brackets.
/// let hb = HyperbandPruner::try_new(1, 27, 3)?;
/// assert_eq!(hb.brackets(), 4);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct HyperbandPruner {
    /// One ASHA pruner per bracket; bracket `s` starts at `min · ηˢ`.
    brackets: Vec<AshaPruner>,
    /// The shared ladder bounds, kept for `min`/`max`/`η` accessors.
    min_resource: u64,
    max_resource: u64,
    reduction_factor: u32,
    /// Which objective dimension to gate on.
    obj: usize,
}

impl HyperbandPruner {
    /// Builds a Hyperband pruner over `(min_resource, max_resource,
    /// reduction_factor)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) for a nonsense
    /// ladder — see [`RungLadder::try_new`].
    pub fn try_new(min_resource: u64, max_resource: u64, reduction_factor: u32) -> Result<Self> {
        // Validate the base ladder once; its error is the schedule's error.
        RungLadder::try_new(min_resource, max_resource, reduction_factor)?;

        // Bracket `s` starts at `min * eta^s`, for every `s` whose first rung is
        // still <= max. Built by repeated multiplication so it can never wrap.
        let mut brackets = Vec::new();
        let mut start = min_resource;
        loop {
            let ladder = RungLadder::try_new(start, max_resource, reduction_factor)?;
            brackets.push(AshaPruner::new_with_ladder(ladder));
            let Some(next) = start.checked_mul(u64::from(reduction_factor)) else {
                break;
            };
            if next > max_resource {
                break;
            }
            start = next;
        }
        Ok(Self {
            brackets,
            min_resource,
            max_resource,
            reduction_factor,
            obj: 0,
        })
    }

    /// Builds a Hyperband pruner with the [default reduction
    /// factor](super::DEFAULT_REDUCTION_FACTOR).
    ///
    /// # Errors
    ///
    /// As [`try_new`](HyperbandPruner::try_new).
    pub fn try_new_with_default_eta(min_resource: u64, max_resource: u64) -> Result<Self> {
        Self::try_new(min_resource, max_resource, super::DEFAULT_REDUCTION_FACTOR)
    }

    /// Selects which objective dimension to gate on (default `0`), propagating it
    /// to every bracket.
    #[must_use]
    pub fn with_objective(mut self, objective_index: usize) -> Self {
        self.obj = objective_index;
        self.brackets = self
            .brackets
            .into_iter()
            .map(|bracket| bracket.with_objective(objective_index))
            .collect();
        self
    }

    /// The number of brackets.
    #[must_use]
    pub fn brackets(&self) -> u32 {
        // The count is `s_max + 1`, a tiny number well within u32.
        u32::try_from(self.brackets.len()).unwrap_or(u32::MAX)
    }

    /// The first rung's resource.
    #[must_use]
    pub const fn min_resource(&self) -> u64 {
        self.min_resource
    }

    /// The finish line.
    #[must_use]
    pub const fn max_resource(&self) -> u64 {
        self.max_resource
    }

    /// The geometric factor `η`.
    #[must_use]
    pub const fn reduction_factor(&self) -> u32 {
        self.reduction_factor
    }

    /// The bracket a trial is assigned to.
    #[must_use]
    pub fn bracket_for(&self, view: &StudyView, number: TrialNumber) -> u32 {
        rung::bracket_of(view.study(), number, self.brackets())
    }
}

impl Scheduler for HyperbandPruner {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    /// Assigns the trial to its bracket and applies that bracket's ASHA rule
    /// against the same-bracket occupants; see the [type docs](HyperbandPruner).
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
        let [direction] = study.directions() else {
            return Ok(Decision::Continue); // multi-objective: nothing to rank by
        };
        let n_brackets = self.brackets();
        let bracket_id = rung::bracket_of(study.study(), trial.number, n_brackets);
        let Some(bracket) = self.brackets.get(bracket_id as usize) else {
            return Ok(Decision::Continue);
        };
        // Is `step` a rung of *this* bracket's ladder?
        let Some(rung) = bracket.ladder().rung_at_step(step) else {
            return Ok(Decision::Continue);
        };
        let Some(resource) = bracket.ladder().resource_at(rung) else {
            return Ok(Decision::Continue);
        };
        // Only trials in the same bracket compete at the rung.
        let study_id = study.study();
        let decision =
            bracket.decide_in_bracket(study, resource, trial.number, value, *direction, |number| {
                rung::bracket_of(study_id, number, n_brackets) == bracket_id
            });
        Ok(decision)
    }

    /// `None`: bracket assignment is a pure function and rung tables are derived
    /// from the [`StudyView`] — nothing to persist.
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::super::rung;
    use super::HyperbandPruner;
    use crate::direction::Direction;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::{Decision, Scheduler};
    use crate::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState};
    use crate::view::StudyView;

    const STUDY: StudyId = StudyId::new(1);

    #[test]
    fn the_bracket_schedule_counts_correctly() {
        // 1,3,9,27 all <= 27 -> 4 brackets.
        assert_eq!(HyperbandPruner::try_new(1, 27, 3).unwrap().brackets(), 4);
        // 1,3,9 <= 20, 27 > 20 -> 3 brackets.
        assert_eq!(HyperbandPruner::try_new(1, 20, 3).unwrap().brackets(), 3);
        // Single fidelity -> one bracket.
        assert_eq!(HyperbandPruner::try_new(5, 5, 3).unwrap().brackets(), 1);
    }

    #[test]
    fn brackets_partition_trials_deterministically() {
        let hb = HyperbandPruner::try_new(1, 27, 3).unwrap();
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        // The assignment is exactly the documented crc32 trick.
        for n in 0..100_u64 {
            let number = TrialNumber::new(n);
            let assigned = hb.bracket_for(&view, number);
            assert_eq!(assigned, rung::bracket_of(STUDY, number, 4));
            assert!(assigned < 4);
        }
    }

    /// A trial in bracket 0 is gated at that bracket's first rung; a trial that
    /// crc32 places in a different bracket is not gated at the same step.
    #[test]
    fn gating_happens_only_at_the_trials_own_bracket_rungs() {
        let hb = HyperbandPruner::try_new(1, 27, 3).unwrap();
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);

        // Find a trial number in bracket 0 and one in a non-zero bracket.
        let in_b0 = (0..1000)
            .map(TrialNumber::new)
            .find(|&n| rung::bracket_of(STUDY, n, 4) == 0)
            .unwrap();
        let higher = (0..1000)
            .map(TrialNumber::new)
            .find(|&n| rung::bracket_of(STUDY, n, 4) >= 1)
            .unwrap();

        // Bracket 0's first rung is step 1; with an empty history the lone trial
        // is optimistically promoted (Continue) rather than erroring.
        let meta_b0 = TrialMeta::new_with_study_seed(TrialId::new(1), in_b0, 0);
        assert_eq!(
            hb.on_report(&view, &meta_b0, 1, &[0.5]).unwrap(),
            Decision::Continue
        );

        // A trial whose bracket starts above 1 is not gated at step 1 at all.
        let bracket = rung::bracket_of(STUDY, higher, 4);
        let first_rung = hb_first_rung(&hb, bracket);
        if first_rung > 1 {
            let meta_hi = TrialMeta::new_with_study_seed(TrialId::new(2), higher, 0);
            assert_eq!(
                hb.on_report(&view, &meta_hi, 1, &[0.5]).unwrap(),
                Decision::Continue
            );
        }
    }

    /// A prune actually fires within a populated bracket.
    #[test]
    fn a_weak_trial_is_pruned_within_its_bracket() {
        let hb = HyperbandPruner::try_new(1, 27, 3).unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        // Pick a candidate number and its bracket, then fill that bracket's first
        // rung with strong competitors.
        let candidate = TrialNumber::new(9);
        let n_brackets = 4;
        let bracket = rung::bracket_of(STUDY, candidate, n_brackets);
        let first_rung = hb_first_rung(&hb, bracket);
        // Populate six same-bracket occupants with good values at the first rung.
        let mut placed = 0;
        let mut n = 0_u64;
        while placed < 6 {
            let num = TrialNumber::new(1_000 + n);
            n += 1;
            if rung::bracket_of(STUDY, num, n_brackets) != bracket {
                continue;
            }
            let mut t = FrozenTrial::new(TrialId::new(1_000 + n), num, STUDY, 0);
            t.state = TrialState::Complete;
            t.intermediates = vec![Intermediate {
                step: first_rung,
                values: vec![1.0],
            }];
            view.upsert(t);
            placed += 1;
        }
        // The candidate, in the same bracket, reports a terrible value at the
        // first rung -> pruned.
        let meta = TrialMeta::new_with_study_seed(TrialId::new(9), candidate, 0);
        assert_eq!(
            hb.on_report(&view, &meta, first_rung, &[999.0]).unwrap(),
            Decision::Prune
        );
        // A great value -> promoted.
        assert_eq!(
            hb.on_report(&view, &meta, first_rung, &[0.1]).unwrap(),
            Decision::Continue
        );
    }

    #[test]
    fn multi_objective_and_state_are_inert() {
        let hb = HyperbandPruner::try_new(1, 27, 3).unwrap();
        let multi = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
        let meta = TrialMeta::new_with_study_seed(TrialId::new(1), TrialNumber::new(0), 0);
        assert_eq!(
            hb.on_report(&multi, &meta, 1, &[1.0, 2.0]).unwrap(),
            Decision::Continue
        );
        assert!(hb.state().unwrap().is_none());
    }

    /// The first rung resource of a Hyperband bracket.
    fn hb_first_rung(hb: &HyperbandPruner, bracket: u32) -> u64 {
        // bracket s starts at min * eta^s.
        let mut r = hb.min_resource();
        for _ in 0..bracket {
            r *= u64::from(hb.reduction_factor());
        }
        r
    }
}
