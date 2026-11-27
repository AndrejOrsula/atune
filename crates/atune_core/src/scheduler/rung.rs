//! Successive-halving rungs and brackets — the reusable multi-fidelity core.
//!
//! Both [`AshaPruner`](super::AshaPruner) and
//! [`HyperbandPruner`](super::HyperbandPruner) are thin policies over the two
//! pieces here, and DEHB reuses them unchanged:
//!
//! - a [`RungLadder`] — the geometric ladder of resource levels
//!   `min · η⁰, min · η¹, …` where trials are checked, derived once from
//!   `(min_resource, max_resource, reduction_factor)`;
//! - the async promotion rule [`is_promotable`] — whether a value belongs to
//!   the top `1/η` of the values that have reached a rung so far;
//! - the storage-free, deterministic bracket assignment [`bracket_of`], the
//!   `crc32(study, trial) mod n_brackets` trick that lets Hyperband place a
//!   trial in a bracket without any shared state.
//!
//! # The rung table is *derived*, never a side-table of attr-string hacks
//!
//! Optuna records each trial's rung membership as `system_attrs` strings
//! (`completed_rung_3 → 0.71`); `atune` does not. The frozen
//! [`Scheduler::on_report`](super::Scheduler::on_report) seam
//! hands a [`StudyView`] — a read model of every trial and its typed
//! intermediate reports — and *nothing else* (no storage handle). So a rung's
//! occupants are recovered from that typed history with [`competitors_at_rung`]
//! at decision time, exactly as [`Tpe`](crate::sampler::Tpe) recomputes its
//! model from the view rather than caching it. The result is strictly better
//! than a persisted side-table: it is typed, it cannot desynchronise across
//! processes, and it needs no write path the frozen seam does not have.
//! [`RungTable`] is the typed shape that same data takes when a caller wants to
//! *store* it (round-trips through a [`StateBlob`](crate::storage::StateBlob) on
//! [`Scope::Scheduler`](crate::storage::Scope::Scheduler)) — see
//! [`AshaPruner::rung_table`](super::AshaPruner::rung_table).
// Design provenance:
// the scheduler seam, typed state and the bracket rule —
// `docs/extending/scheduler.md`.

use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialNumber};
use crate::trial::{FrozenTrial, Intermediate, TrialState};
use crate::view::StudyView;
use core::cmp;
use serde::{Deserialize, Serialize};

/// The smallest reduction factor that makes a ladder grow.
///
/// `η = 1` would repeat the same resource level forever; a ladder needs at
/// least a doubling to have distinct rungs.
pub const MIN_REDUCTION_FACTOR: u32 = 2;

/// A geometric ladder of resource levels where successive-halving schedulers
/// compare and prune trials.
///
/// The rungs are `min_resource · reduction_factorⁱ` for `i = 0, 1, …` while the
/// level stays **strictly below** `max_resource` — a trial that reaches
/// `max_resource` has finished and needs no promotion decision, and comparing it
/// there would replace its true objective value with a mid-run report. A ladder
/// whose `min_resource == max_resource` therefore has **no rungs at all**: there
/// is no fidelity to trade, so nothing is ever pruned (a clean degenerate case,
/// not an error).
///
/// ```
/// use atune_core::scheduler::RungLadder;
///
/// // η = 3, from 1 up to 27: comparison rungs are 1, 3, 9 (27 is the finish line).
/// let ladder = RungLadder::try_new(1, 27, 3)?;
/// assert_eq!(ladder.rungs(), [1, 3, 9]);
/// assert_eq!(ladder.rung_at_step(9), Some(2));
/// assert_eq!(ladder.rung_at_step(5), None); // between rungs
/// assert_eq!(ladder.rung_at_step(27), None); // the finish line is not a rung
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RungLadder {
    /// The first rung's resource level; at least `1`.
    min_resource: u64,
    /// The resource level a trial runs to; the finish line, never a rung.
    max_resource: u64,
    /// The geometric factor between consecutive rungs; at least
    /// [`MIN_REDUCTION_FACTOR`].
    reduction_factor: u32,
    /// The resource levels where trials are compared, ascending, each below
    /// `max_resource`.
    rungs: Vec<u64>,
}

impl RungLadder {
    /// Builds the ladder for `(min_resource, max_resource, reduction_factor)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `min_resource` is `0`, if `max_resource <
    /// min_resource`, or if <code>reduction_factor < [MIN_REDUCTION_FACTOR]</code> — none
    /// of which describe a usable ladder, and each of which is reported rather
    /// than clamped so the caller learns its schedule was nonsense.
    pub fn try_new(min_resource: u64, max_resource: u64, reduction_factor: u32) -> Result<Self> {
        if min_resource == 0 {
            return Err(Error::InvalidSpace(
                "a rung ladder needs min_resource >= 1: a rung at step 0 would compare trials \
                 before they run"
                    .into(),
            ));
        }
        if max_resource < min_resource {
            return Err(Error::InvalidSpace(format!(
                "max_resource ({max_resource}) is below min_resource ({min_resource})"
            )));
        }
        if reduction_factor < MIN_REDUCTION_FACTOR {
            return Err(Error::InvalidSpace(format!(
                "reduction_factor ({reduction_factor}) must be at least {MIN_REDUCTION_FACTOR}"
            )));
        }
        let mut rungs = Vec::new();
        let mut level = min_resource;
        while level < max_resource {
            rungs.push(level);
            // Saturating so a wide ladder can never wrap; once it saturates it
            // is >= max_resource and the loop ends.
            level = level.saturating_mul(u64::from(reduction_factor));
        }
        Ok(Self {
            min_resource,
            max_resource,
            reduction_factor,
            rungs,
        })
    }

    /// Resource levels where trials are compared, ascending.
    #[must_use]
    pub fn rungs(&self) -> &[u64] {
        &self.rungs
    }

    /// The first rung's resource level.
    #[must_use]
    pub const fn min_resource(&self) -> u64 {
        self.min_resource
    }

    /// The finish line — the resource a promoted trial runs to.
    #[must_use]
    pub const fn max_resource(&self) -> u64 {
        self.max_resource
    }

    /// The geometric factor between consecutive rungs.
    #[must_use]
    pub const fn reduction_factor(&self) -> u32 {
        self.reduction_factor
    }

    /// The number of comparison rungs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rungs.len()
    }

    /// `true` when no comparison is needed — the single-fidelity degenerate
    /// case `min_resource == max_resource`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rungs.is_empty()
    }

    /// The index of the rung a report at `step` lands **exactly** on, if any.
    ///
    /// A promotion decision is made only at a report whose `step` equals a rung
    /// level, so that the value being judged is the trial's value *at that
    /// resource* — the same resource every competitor is judged at. A report
    /// between rungs (or at the finish line `max_resource`) returns `None` and
    /// is not compared. If a trial never reports at a rung level, it is not
    /// compared there and cannot be pruned there. See
    /// [`AshaPruner`](super::AshaPruner).
    #[must_use]
    pub fn rung_at_step(&self, step: u64) -> Option<usize> {
        self.rungs.iter().position(|&level| level == step)
    }

    /// The resource level of rung `index`, if it exists.
    #[must_use]
    pub fn resource_at(&self, index: usize) -> Option<u64> {
        self.rungs.get(index).copied()
    }
}

/// A trial's objective value at an exact resource level `step`, if it reported
/// one.
///
/// `obj` selects the objective dimension (these schedulers compare one
/// objective). Reports are matched by an exact `step` equality, which is what
/// makes every trial's rung value the value *at that resource* rather than
/// whatever it last happened to report.
#[must_use]
pub fn value_at_step(trial: &FrozenTrial, step: u64, obj: usize) -> Option<f64> {
    trial
        .intermediates
        .iter()
        .find(|Intermediate { step: reported, .. }| *reported == step)
        .and_then(|Intermediate { values, .. }| values.get(obj).copied())
}

/// Whether a trial's life-cycle state lets it occupy a rung — or, by the same
/// rule, a [`Pbt`](super::Pbt) population interval or the
/// [`FreezeThaw`](super::FreezeThaw) extrapolation bar.
///
/// A rung records "which trials reached this resource, and how they did". A
/// `Failed` trial crashed — it is invisible to samplers ([`StudyView::visible`])
/// and must not set the promotion bar either — and a `Waiting` trial has no
/// reports. Everything else (`Complete`, `Pruned`, `Running`, `Paused`) that
/// reported at the rung is a legitimate occupant, including a trial that was
/// itself pruned *at* that rung and a still-running trial that has passed it
/// (the asynchronous part of ASHA). The same admission makes a pruned trial an
/// eligible [`Pbt`](super::Pbt) exploit donor, and the facade's PB2 calls
/// this predicate, so a pruned trial is also PB2 model data. Both are intended
/// and documented on [`Pbt`](super::Pbt#pruned-members-and-small-populations).
#[must_use]
pub const fn occupies_population(state: TrialState) -> bool {
    matches!(
        state,
        TrialState::Complete | TrialState::Pruned | TrialState::Running | TrialState::Paused
    )
}

/// The values of every trial that has reached the rung at `resource` so far —
/// the rung's competitors, recovered from the typed [`StudyView`].
///
/// `in_bracket` filters by [`Hyperband`](super::HyperbandPruner) bracket
/// membership (a trial competes only against its own bracket); pass `|_| true`
/// for a plain [`AshaPruner`](super::AshaPruner), whose whole study is one
/// bracket. A resumed reporting trial can already be in the view with an
/// earlier value at this rung, so a caller excludes the reporter through
/// `in_bracket` and adds its current value explicitly.
#[must_use]
pub(crate) fn competitors_at_rung(
    view: &StudyView,
    resource: u64,
    obj: usize,
    in_bracket: impl Fn(TrialNumber) -> bool,
) -> Vec<f64> {
    view.all()
        .filter(|trial| occupies_population(trial.state) && in_bracket(trial.number))
        .filter_map(|trial| value_at_step(trial, resource, obj))
        .collect()
}

/// The asynchronous successive-halving promotion rule.
///
/// `competing` is every value that has reached the rung, **including
/// `candidate`** — the value now being judged. The trial is *promotable* (may
/// continue past the rung) exactly when it is in the top `1/reduction_factor` of
/// those values; otherwise it is pruned.
///
/// The exact rule (Optuna's, made direction-aware):
///
/// - `promoted = competing.len() / reduction_factor` (floored) is how many of
///   the `n` occupants are promoted.
/// - **Optimistic bootstrap.** When `promoted == 0` — fewer than
///   `reduction_factor` trials have reached the rung — the candidate is
///   promoted. Without this the first `reduction_factor − 1` trials to reach a
///   rung would all be pruned and no baseline could ever form.
/// - Otherwise the candidate is promoted iff it is at least as good as the
///   `promoted`-th best value: rank the values best-first, and promote when the
///   candidate is not strictly worse than the one at index `promoted − 1`.
///
/// # NaN
///
/// A `NaN` candidate is **never** promotable (a diverged run at a rung is
/// pruned). `NaN` competitors are sorted to the worst end, so they never
/// displace a finite trial from the promotable set.
#[must_use]
pub fn is_promotable(
    competing: &[f64],
    candidate: f64,
    direction: Direction,
    reduction_factor: u32,
) -> bool {
    // This helper is public and can be called without first constructing a
    // `RungLadder`. Refuse the invalid schedule before the division below;
    // callers that need a typed configuration error should use
    // `RungLadder::try_new`, while this predicate remains total for direct inputs.
    if reduction_factor < MIN_REDUCTION_FACTOR {
        return false;
    }
    if candidate.is_nan() {
        return false;
    }
    let n = competing.len();
    let promoted = n / (reduction_factor as usize);
    if promoted == 0 {
        return true;
    }
    let mut ranked = competing.to_vec();
    ranked.sort_by(|a, b| rank_best_first(*a, *b, direction));
    // `promoted >= 1` here, and `promoted <= n`, so the index is in bounds.
    let threshold = ranked[promoted - 1];
    // Promotable when the candidate is *not strictly worse* than the threshold,
    // i.e. the threshold is not strictly better than the candidate. A NaN
    // threshold (possible only when almost every occupant diverged) is not
    // better than the finite candidate, so the candidate is promoted — correct,
    // it is among the few finite runs.
    !direction.is_better(threshold, candidate)
}

/// Orders two objective values best-first for `direction`, with `NaN` always
/// last (worst).
fn rank_best_first(a: f64, b: f64, direction: Direction) -> cmp::Ordering {
    use core::cmp::Ordering::{Equal, Greater, Less};
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Equal,
        (true, false) => Greater, // a is worst
        (false, true) => Less,    // b is worst
        (false, false) => {
            if direction.is_better(a, b) {
                Less
            } else if direction.is_better(b, a) {
                Greater
            } else {
                Equal
            }
        }
    }
}

/// One rung of a [`RungTable`]: the resource level and every value that reached
/// it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RungOccupancy {
    /// The rung's resource level.
    pub resource: u64,
    /// The occupants' objective values, in trial-number order (the order
    /// [`StudyView`] iterates).
    pub values: Vec<f64>,
}

/// The typed, serializable snapshot of a whole ladder's occupancy.
///
/// This is the shape the design mandates for rung state:
/// [`Scope::Scheduler`](crate::storage::Scope::Scheduler) data, not
/// attribute-string hacks. `atune` *derives* it
/// from the [`StudyView`] on demand ([`AshaPruner::rung_table`](super::AshaPruner::rung_table))
/// rather than maintaining it as a mutable side-table, but the type exists so a
/// caller can persist or ship it — it round-trips through a
/// [`StateBlob`](crate::storage::StateBlob) unchanged.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RungTable {
    /// One entry per comparison rung, ascending by resource.
    pub rungs: Vec<RungOccupancy>,
}

impl RungTable {
    /// Derives the whole ladder's occupancy from the study snapshot.
    ///
    /// `in_bracket` scopes it to one Hyperband bracket (pass `|_| true` for a
    /// plain ladder). Purely a read of the typed history — the same recovery the
    /// live promotion path does per rung, assembled across every rung for
    /// observability, testing and (optional) persistence.
    #[must_use]
    pub fn build(
        view: &StudyView,
        ladder: &RungLadder,
        obj: usize,
        in_bracket: impl Fn(TrialNumber) -> bool,
    ) -> Self {
        let rungs: Vec<RungOccupancy> = ladder
            .rungs()
            .iter()
            .map(|&resource| RungOccupancy {
                resource,
                values: competitors_at_rung(view, resource, obj, &in_bracket),
            })
            .collect();
        Self { rungs }
    }
}

/// The IEEE (reflected, polynomial `0xEDB8_8320`) CRC-32 of `bytes`.
///
/// The standard `zlib.crc32`: its check value over `b"123456789"` is
/// `0xCBF4_3926`, pinned by test. Used only for the storage-free Hyperband
/// bracket assignment — never as a cryptographic hash.
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            // 0 when the low bit is clear, all-ones when set — a branchless
            // conditional xor of the polynomial.
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Which Hyperband bracket a trial belongs to — deterministic, storage-free.
///
/// `crc32(study ‖ trial_number) mod n_brackets`, where the input is the 16 bytes
/// of the study id followed by the trial number, each big-endian. Because it
/// is a pure function of identifiers
/// every worker already has, no bracket-assignment state is shared or persisted:
/// two processes place the same trial in the same bracket by computing, not by
/// coordinating. `n_brackets <= 1` collapses to the single bracket `0`.
#[must_use]
pub fn bracket_of(study: StudyId, number: TrialNumber, n_brackets: u32) -> u32 {
    if n_brackets <= 1 {
        return 0;
    }
    let mut bytes = [0_u8; 16];
    bytes[..8].copy_from_slice(&study.get().to_be_bytes());
    bytes[8..].copy_from_slice(&number.get().to_be_bytes());
    crc32_ieee(&bytes) % n_brackets
}

#[cfg(test)]
mod tests {
    use super::{RungLadder, RungTable};
    use crate::direction::Direction;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::storage::StateBlob;
    use crate::trial::{FrozenTrial, Intermediate, TrialState};
    use crate::view::StudyView;

    const STUDY: StudyId = StudyId::new(1);

    fn trial(number: u64, state: TrialState, curve: &[(u64, f64)]) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(1000 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = state;
        trial.intermediates = curve
            .iter()
            .map(|&(s, v)| Intermediate {
                step: s,
                values: vec![v],
            })
            .collect();
        trial
    }

    // ---- occupancy ---------------------------------------------------------

    #[test]
    fn occupancy_admits_reporting_states_only() {
        for (state, occupies) in [
            (TrialState::Waiting, false),
            (TrialState::Running, true),
            (TrialState::Paused, true),
            (TrialState::Complete, true),
            (TrialState::Pruned, true),
            (TrialState::Failed, false),
        ] {
            assert_eq!(super::occupies_population(state), occupies, "{state:?}");
        }
    }

    /// `value_at_step` matches the step exactly, takes the first report at a
    /// repeated step, and selects the objective column.
    #[test]
    fn value_at_step_reads_the_first_exact_report_of_one_objective() {
        let mut t = trial(0, TrialState::Running, &[]);
        t.intermediates = vec![
            Intermediate {
                step: 2,
                values: vec![0.5, 7.0],
            },
            Intermediate {
                step: 4,
                values: vec![0.25],
            },
            Intermediate {
                step: 2,
                values: vec![0.9, 8.0],
            },
        ];
        assert_eq!(super::value_at_step(&t, 2, 0), Some(0.5));
        assert_eq!(super::value_at_step(&t, 2, 1), Some(7.0));
        assert_eq!(super::value_at_step(&t, 4, 0), Some(0.25));
        assert_eq!(
            super::value_at_step(&t, 4, 1),
            None,
            "missing objective column"
        );
        assert_eq!(super::value_at_step(&t, 3, 0), None, "no report at step 3");
    }

    // ---- the ladder --------------------------------------------------------

    #[test]
    fn ladder_rungs_stop_below_the_finish_line() {
        let ladder = RungLadder::try_new(1, 27, 3).unwrap();
        assert_eq!(ladder.rungs(), [1, 3, 9]);
        assert_eq!(ladder.rung_at_step(1), Some(0));
        assert_eq!(ladder.rung_at_step(9), Some(2));
        assert_eq!(
            ladder.rung_at_step(27),
            None,
            "the finish line is not a rung"
        );
        assert_eq!(ladder.rung_at_step(4), None, "between rungs");
        assert_eq!(ladder.resource_at(1), Some(3));
        assert_eq!(ladder.resource_at(9), None);
    }

    #[test]
    fn a_single_fidelity_ladder_has_no_rungs_and_is_clean() {
        // min == max: no resource trade or comparison is needed; this is valid.
        let ladder = RungLadder::try_new(5, 5, 3).unwrap();
        assert!(ladder.is_empty());
        assert_eq!(ladder.rung_at_step(5), None);
        // A single comparison rung is valid too.
        let single = RungLadder::try_new(5, 10, 3).unwrap();
        assert_eq!(single.rungs(), [5], "5 < 10, 15 >= 10");
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn ladder_rejects_nonsense_schedules_without_panicking() {
        let _ = RungLadder::try_new(0, 10, 3).expect_err("rung at step 0");
        let _ = RungLadder::try_new(10, 5, 3).expect_err("max below min");
        let _ = RungLadder::try_new(1, 10, 1).expect_err("reduction factor 1");
        let _ = RungLadder::try_new(1, 10, 0).expect_err("reduction factor 0");
    }

    #[test]
    fn a_wide_ladder_saturates_instead_of_wrapping() {
        let ladder = RungLadder::try_new(1, u64::MAX, 10).unwrap();
        // Ascending, strictly below max, and it terminated.
        assert!(ladder.rungs().windows(2).all(|w| w[0] < w[1]));
        assert!(ladder.rungs().iter().all(|&r| r < u64::MAX));
    }

    // ---- the promotion rule ------------------------------------------------

    /// The ASHA-critical rule: a value in the top `1/η` is promoted, one below
    /// it is pruned, at a hand-constructed rung.
    #[test]
    fn top_fraction_is_promoted_and_the_rest_pruned() {
        // Minimize, η = 3. Five occupants already at the rung.
        let existing = [10.0, 20.0, 30.0, 40.0, 50.0];
        let dir = Direction::Minimize;

        // A good candidate: with it, n = 6, promoted = 2, best-first threshold
        // is the 2nd best (10.0); 5.0 is at least as good -> promote.
        let good = 5.0;
        let mut with_good = existing.to_vec();
        with_good.push(good);
        assert!(super::is_promotable(&with_good, good, dir, 3));

        // A poor candidate: threshold is the 2nd best (20.0); 45.0 is worse ->
        // prune.
        let poor = 45.0;
        let mut with_poor = existing.to_vec();
        with_poor.push(poor);
        assert!(!super::is_promotable(&with_poor, poor, dir, 3));
    }

    #[test]
    fn maximize_flips_who_is_promoted() {
        let existing = [10.0, 20.0, 30.0, 40.0, 50.0];
        let dir = Direction::Maximize;
        // For maximize the best are the largest. n = 6, promoted = 2, threshold
        // is the 2nd largest (40.0). 45.0 beats it -> promote; 15.0 -> prune.
        let mut a = existing.to_vec();
        a.push(45.0);
        assert!(super::is_promotable(&a, 45.0, dir, 3));
        let mut b = existing.to_vec();
        b.push(15.0);
        assert!(!super::is_promotable(&b, 15.0, dir, 3));
    }

    #[test]
    fn the_first_few_trials_at_a_rung_are_optimistically_promoted() {
        // n < reduction_factor -> promoted == 0 -> everyone promoted, so a rung
        // baseline can form. One lone trial (the degenerate "one trial") is
        // clean, not a panic.
        assert!(super::is_promotable(&[7.0], 7.0, Direction::Minimize, 3));
        assert!(super::is_promotable(
            &[7.0, 100.0],
            100.0,
            Direction::Minimize,
            3
        ));
    }

    #[test]
    fn a_nan_candidate_is_never_promoted_but_nan_competitors_do_not_block() {
        // A diverged candidate is pruned.
        assert!(!super::is_promotable(
            &[1.0, 2.0, 3.0, f64::NAN],
            f64::NAN,
            Direction::Minimize,
            3
        ));
        // A diverged competitor sorts worst and does not push a good candidate
        // out of the promotable set.
        assert!(super::is_promotable(
            &[f64::NAN, 2.0, 3.0, 1.0],
            1.0,
            Direction::Minimize,
            3
        ));
    }

    #[test]
    fn a_direct_zero_reduction_factor_is_rejected_without_panicking() {
        assert!(!super::is_promotable(
            &[1.0, 2.0],
            1.0,
            Direction::Minimize,
            0
        ));
    }

    // ---- rung recovery from the view ---------------------------------------

    #[test]
    fn competitors_are_recovered_at_the_exact_resource() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(
            0,
            TrialState::Complete,
            &[(1, 0.5), (3, 0.4), (9, 0.3)],
        ));
        view.upsert(trial(1, TrialState::Running, &[(1, 0.7), (3, 0.6)]));
        view.upsert(trial(
            2,
            TrialState::Failed,
            &[(1, 0.9), (3, 0.8), (9, 0.1)],
        ));
        view.upsert(trial(3, TrialState::Waiting, &[]));

        // At rung 3: complete + running occupy it; failed is excluded.
        let mut at3 = super::competitors_at_rung(&view, 3, 0, |_| true);
        at3.sort_by(f64::total_cmp);
        assert_eq!(at3, [0.4, 0.6]);
        // At rung 9: only the completed trial reported there.
        assert_eq!(super::competitors_at_rung(&view, 9, 0, |_| true), [0.3]);
        assert_eq!(
            super::value_at_step(view.get(TrialNumber::new(0)).unwrap(), 3, 0),
            Some(0.4)
        );
        assert_eq!(
            super::value_at_step(view.get(TrialNumber::new(0)).unwrap(), 4, 0),
            None
        );
    }

    /// The typed rung table round-trips through a state blob — the design's
    /// "typed rung tables in `Scope::Scheduler`, not attr-string hacks".
    #[test]
    fn a_rung_table_round_trips_through_a_state_blob() {
        let ladder = RungLadder::try_new(1, 27, 3).unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(
            0,
            TrialState::Complete,
            &[(1, 0.5), (3, 0.4), (9, 0.3)],
        ));
        view.upsert(trial(1, TrialState::Complete, &[(1, 0.7), (3, 0.6)]));

        let table = RungTable::build(&view, &ladder, 0, |_| true);
        let [first, _, third] = table.rungs.as_slice() else {
            panic!("expected three rungs");
        };
        assert_eq!(first.resource, 1);
        assert_eq!(first.values, [0.5, 0.7]);
        assert_eq!(third.values, [0.3], "only trial 0 reached rung 9");

        let blob = StateBlob::encode("atune.asha", 1, &table).unwrap();
        assert!(blob.is("atune.asha", 1));
        assert_eq!(blob.decode::<RungTable>().unwrap(), table);
    }

    // ---- crc32 + brackets --------------------------------------------------

    /// The standard CRC-32 check value pins the implementation to real IEEE
    /// `crc32`, so the expected bracket value below is reproducible with any zlib.
    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(super::crc32_ieee(b"123456789"), 0xcbf4_3926);
        assert_eq!(super::crc32_ieee(b""), 0);
    }

    #[test]
    fn bracket_assignment_is_the_exact_crc32_value() {
        // The documented encoding: study id then trial number, big-endian.
        let study = StudyId::new(1);
        let number = TrialNumber::new(7);
        let mut bytes = [0_u8; 16];
        bytes[..8].copy_from_slice(&1_u64.to_be_bytes());
        bytes[8..].copy_from_slice(&7_u64.to_be_bytes());
        let expected = super::crc32_ieee(&bytes) % 4;
        assert_eq!(super::bracket_of(study, number, 4), expected);
        // A single bracket is always 0, whatever the ids.
        assert_eq!(super::bracket_of(study, number, 1), 0);
        assert_eq!(super::bracket_of(study, number, 0), 0);
        // And every bracket is in range.
        for n in 0..64_u64 {
            assert!(super::bracket_of(study, TrialNumber::new(n), 5) < 5);
        }
    }
}
