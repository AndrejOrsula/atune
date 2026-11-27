//! Median / percentile stopping, with a variance-aware variant for noisy
//! curves.
//!
//! At each report the pruner compares the trial's value **at that step** against
//! the distribution of values the completed trials reached at the *same* step:
//! if the trial is worse than the `p`-th percentile of that distribution
//! (`p = 50` is the median), it is pruned. Direction decides which side is
//! "worse" — never a hard-coded min/max.
//!
//! # The variance-aware variant
//!
//! RL learning curves are noisy, so a plain percentile prunes trials that are
//! only *momentarily* behind. [`MedianPruner::new_with_variance_aware`] prunes only when
//! the gap to the percentile **exceeds a dispersion estimate** of the
//! competitors at that step (their standard deviation or interquartile range,
//! scaled by [`kappa`](MedianPruner::with_kappa)) — so noise alone, whose gaps
//! are of the order of that dispersion, never prunes. Set it when the objective
//! is a single noisy sample per step; leave it off when each report already
//! averages many episodes.

use super::api::{Decision, FanReportMode, Scheduler, SchedulerState};
use super::rung;
use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::trial::TrialMeta;
use crate::view::StudyView;

/// How the variance-aware variant estimates the spread of the competitors at a
/// step.
/// This enum may gain variants; downstream matches must handle unknown variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Dispersion {
    /// The population standard deviation of the competitors' values.
    #[default]
    Std,
    /// The interquartile range (`Q3 − Q1`), robust to a single outlier seed.
    Iqr,
}

/// Median / percentile stopping.
///
/// Prunes a trial reporting at step *k* when its value is worse than the `p`-th
/// percentile of the values that the **completed** trials reached at step *k*.
///
/// # Warm-up guards (Optuna's `n_startup_trials` / `n_warmup_steps`)
///
/// Two guards keep the pruner from acting on noise or on an empty baseline:
///
/// - [`with_startup_trials`](MedianPruner::with_startup_trials) — no pruning
///   until at least this many trials have **completed** (default `5`). Early on
///   there is no trustworthy baseline.
/// - [`with_warmup_steps`](MedianPruner::with_warmup_steps) — no pruning at a
///   step below this (default `0`). RL curves are often worst right after
///   initialization.
/// - [`with_min_trials`](MedianPruner::with_min_trials) — the percentile is only
///   formed once at least this many competitors reported at the step itself
///   (default `1`).
///
/// # Direction awareness
///
/// "Worse than the percentile" is resolved through
/// [`Direction::is_better`], so a `Maximize` and a `Minimize` study prune
/// *opposite* trials on the same curves. For a `Maximize` study the `(100 − p)`-th
/// percentile is used, so `p = 50` is the median for both.
///
/// # Multi-objective
///
/// There is no single "worse than the median" across a Pareto front, so on a
/// multi-objective study this pruner **never prunes** (returns
/// [`Decision::Continue`]) rather than guess a total order and risk pruning a
/// Pareto-optimal trial. Single-objective studies compare their sole objective.
///
/// # Determinism
///
/// The decision is a pure function of the [`StudyView`] the trial was handed at
/// ask time, so it depends on *which other trials had completed by then* — which
/// under parallelism is completion-order dependent. A median-scheduled study is
/// therefore **replayable, not pre-determined**, exactly like a
/// history-dependent sampler ([where determinism
/// stops](https://andrejorsula.github.io/atune/latest/concepts/determinism/)). Under a single worker with a fixed
/// seed the completion order is fixed, so the pruning is fully reproducible.
///
/// ```
/// use atune_core::scheduler::MedianPruner;
///
/// // Plain median, no pruning until 10 trials have completed.
/// let pruner = MedianPruner::new().with_startup_trials(10);
///
/// // The variance-aware variant: prune only past 1 standard deviation of noise.
/// let robust = MedianPruner::new_with_variance_aware();
/// # let _ = (pruner, robust);
/// ```
#[derive(Debug, Clone)]
pub struct MedianPruner {
    /// The percentile in `(0, 100)`; `50` is the median.
    percentile: f64,
    /// Minimum completed trials before any pruning.
    startup_trials: usize,
    /// Minimum step before any pruning.
    warmup_steps: u64,
    /// Minimum competitors at a step before the percentile is trusted.
    min_trials: usize,
    /// The dispersion check for the variance-aware variant; `None` is the plain
    /// percentile.
    dispersion: Option<Dispersion>,
    /// How many dispersions the gap must exceed to prune (variance-aware only).
    kappa: f64,
    /// Objective dimension used for comparison.
    obj: usize,
}

impl Default for MedianPruner {
    /// The plain median with default guards — see [`MedianPruner::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl MedianPruner {
    /// The plain median pruner: `p = 50`, `startup_trials = 5`,
    /// `warmup_steps = 0`, `min_trials = 1`, no dispersion check.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            percentile: 50.0,
            startup_trials: 5,
            warmup_steps: 0,
            min_trials: 1,
            dispersion: None,
            kappa: 1.0,
            obj: 0,
        }
    }

    /// A percentile pruner at `percentile` (in `(0, 100)`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `percentile`
    /// is not strictly inside `(0, 100)` — `0` or `100` would prune everything or
    /// nothing.
    pub fn try_new_with_percentile(percentile: f64) -> Result<Self> {
        if !(percentile.is_finite() && percentile > 0.0 && percentile < 100.0) {
            return Err(Error::InvalidSpace(format!(
                "percentile must be finite and in (0, 100), got {percentile}"
            )));
        }
        Ok(Self {
            percentile,
            ..Self::new()
        })
    }

    /// The variance-aware median: prune only when the gap to the median exceeds
    /// one [`Dispersion::Std`] of the competitors (see the [type
    /// docs](MedianPruner#the-variance-aware-variant-docs04-rl-and-oniromd-a2)).
    #[must_use]
    pub const fn new_with_variance_aware() -> Self {
        Self {
            dispersion: Some(Dispersion::Std),
            ..Self::new()
        }
    }

    /// Sets the dispersion measure for variance-aware pruning.
    #[must_use]
    pub const fn with_dispersion(mut self, dispersion: Dispersion) -> Self {
        self.dispersion = Some(dispersion);
        self
    }

    /// Sets the dispersion multiplier `kappa` (variance-aware only): the gap must
    /// exceed `kappa` dispersions to prune. Larger is more forgiving.
    #[must_use]
    pub const fn with_kappa(mut self, kappa: f64) -> Self {
        self.kappa = kappa;
        self
    }

    /// Sets the minimum number of **completed** trials before any pruning.
    #[must_use]
    pub const fn with_startup_trials(mut self, startup_trials: usize) -> Self {
        self.startup_trials = startup_trials;
        self
    }

    /// Sets the minimum step before any pruning.
    #[must_use]
    pub const fn with_warmup_steps(mut self, warmup_steps: u64) -> Self {
        self.warmup_steps = warmup_steps;
        self
    }

    /// Sets the minimum number of competitors at a step before the percentile is
    /// trusted.
    #[must_use]
    pub const fn with_min_trials(mut self, min_trials: usize) -> Self {
        self.min_trials = min_trials;
        self
    }

    /// Selects the objective dimension used for comparison (default `0`).
    #[must_use]
    pub const fn with_objective(mut self, obj: usize) -> Self {
        self.obj = obj;
        self
    }

    /// Checks configuration at the fallible scheduler boundary.
    ///
    /// The public builders remain infallible for compatibility. `min_trials =
    /// 0` is not meaningful: percentile calculation requires a non-empty
    /// competitor set and would otherwise index an empty slice.
    fn validate(&self) -> Result<()> {
        if !(self.percentile.is_finite() && self.percentile > 0.0 && self.percentile < 100.0) {
            return Err(Error::InvalidSpace(format!(
                "percentile must be finite and in (0, 100), got {}",
                self.percentile
            )));
        }
        if !self.kappa.is_finite() || self.kappa < 0.0 {
            return Err(Error::InvalidSpace(format!(
                "median kappa must be finite and non-negative, got {}",
                self.kappa
            )));
        }
        if self.min_trials == 0 {
            return Err(Error::InvalidSpace(
                "median minimum trials must be at least 1".into(),
            ));
        }
        Ok(())
    }

    /// The pruning decision for `value` at `step`, given the study snapshot.
    ///
    /// Factored out of [`on_report`](Scheduler::on_report) so it is directly
    /// testable without driving the whole loop.
    fn decide(&self, view: &StudyView, step: u64, value: f64) -> Decision {
        let [direction] = view.directions() else {
            return Decision::Continue; // multi-objective: no total order to prune by
        };
        if step < self.warmup_steps {
            return Decision::Continue;
        }
        if view.completed().count() < self.startup_trials {
            return Decision::Continue;
        }

        // The competitors: values that completed trials reached at this exact
        // step. NaN reports are dropped — a diverged competitor does not set the
        // bar (Optuna's `nanpercentile`).
        let mut competitors = competitors_at_step(view, step, self.obj);
        if competitors.len() < self.min_trials {
            return Decision::Continue;
        }
        competitors.sort_by(f64::total_cmp);

        // For a maximizing study the good tail is the top, so the cutoff is the
        // (100 - p)-th percentile; p = 50 is the median for both directions.
        let effective = match direction {
            Direction::Minimize => self.percentile,
            Direction::Maximize => 100.0 - self.percentile,
        };
        let reference = percentile_sorted(&competitors, effective);

        // How much worse than the reference the trial is (positive = worse). A
        // NaN value yields a NaN gap, so the `> 0.0` test is false and a diverged
        // trial is not pruned here (ASHA is what prunes divergence).
        let worse_by = match direction {
            Direction::Minimize => value - reference,
            Direction::Maximize => reference - value,
        };
        decision_for_gap(worse_by, &competitors, self.dispersion, self.kappa)
    }
}

fn competitors_at_step(view: &StudyView, step: u64, objective: usize) -> Vec<f64> {
    view.completed()
        .filter_map(|trial| rung::value_at_step(trial, step, objective))
        .filter(|value| !value.is_nan())
        .collect()
}

fn decision_for_gap(
    worse_by: f64,
    competitors: &[f64],
    dispersion: Option<Dispersion>,
    kappa: f64,
) -> Decision {
    if worse_by > 0.0 {
        match dispersion {
            None => Decision::Prune,
            Some(measure) => {
                // Variance-aware: a dispersion estimate needs at least two
                // competitors; with fewer, decline to prune so noise cannot.
                if competitors.len() < 2 {
                    return Decision::Continue;
                }
                let spread = dispersion_sorted(competitors, measure);
                if worse_by > kappa * spread {
                    Decision::Prune
                } else {
                    Decision::Continue
                }
            }
        }
    } else {
        Decision::Continue
    }
}

impl Scheduler for MedianPruner {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    /// Prunes a trial worse than the percentile at its current step; see the
    /// [type docs](MedianPruner).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a
    /// configuration knob is invalid or the selected objective is not present
    /// in the study.
    fn on_report(
        &self,
        study: &StudyView,
        _trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        self.validate()?;
        if self.obj >= study.directions().len() {
            return Err(Error::InvalidSpace(format!(
                "median objective index {} is outside the study's {} objective(s)",
                self.obj,
                study.directions().len()
            )));
        }
        let Some(&value) = values.get(self.obj) else {
            return Ok(Decision::Continue);
        };
        Ok(self.decide(study, step, value))
    }

    /// `None`: the pruner keeps no persistent state, deriving every decision
    /// from the [`StudyView`] (the [`Tpe`](crate::sampler::Tpe) pattern).
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }
}

/// The number of elements as an `f64`, for percentile arithmetic.
#[expect(
    clippy::cast_precision_loss,
    reason = "a competitor count is small, far inside f64's exact-integer range"
)]
fn count(n: usize) -> f64 {
    n as f64
}

/// The `p`-th percentile (`p` in `[0, 100]`) of an **ascending** slice, by
/// linear interpolation between ranks (`NumPy`'s default). The caller guarantees
/// a non-empty, NaN-free, sorted slice.
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    // Rank position in [0, n-1].
    let rank = (p / 100.0) * count(n - 1);
    let lower = rank.floor();
    let frac = rank - lower;
    // `rank` is within [0, n-1], so `lo` is a valid index and `lo + 1` is valid
    // whenever `frac > 0`.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rank is finite and within [0, n-1], so lower is a valid non-negative index"
    )]
    let lo = lower as usize;
    if frac <= 0.0 || lo + 1 >= n {
        return sorted[lo];
    }
    sorted[lo] + frac * (sorted[lo + 1] - sorted[lo])
}

/// The dispersion of an **ascending**, NaN-free slice of at least two elements.
fn dispersion_sorted(sorted: &[f64], measure: Dispersion) -> f64 {
    match measure {
        Dispersion::Std => {
            let mean = sorted.iter().sum::<f64>() / count(sorted.len());
            let variance = sorted
                .iter()
                .map(|v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / count(sorted.len());
            variance.sqrt()
        }
        Dispersion::Iqr => percentile_sorted(sorted, 75.0) - percentile_sorted(sorted, 25.0),
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{Decision, Dispersion, MedianPruner, Scheduler};
    use crate::direction::Direction;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::trial::{FrozenTrial, Intermediate, TrialState};
    use crate::view::StudyView;

    const STUDY: StudyId = StudyId::new(1);

    fn view(direction: Direction) -> StudyView {
        StudyView::new(STUDY, vec![direction], None)
    }

    fn completed(number: u64, curve: &[(u64, f64)]) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(100 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Complete;
        trial.values = curve.last().map(|&(_, v)| vec![v]);
        trial.intermediates = curve
            .iter()
            .map(|&(s, v)| Intermediate {
                step: s,
                values: vec![v],
            })
            .collect();
        trial
    }

    fn view_with_competitors(values: &[f64]) -> StudyView {
        let mut study = view(Direction::Minimize);
        for (number, value) in (0..).zip(values.iter().copied()) {
            study.upsert(completed(number, &[(1, value)]));
        }
        study
    }

    fn meta() -> TrialMeta {
        TrialMeta::new_with_study_seed(TrialId::new(9), TrialNumber::new(9), 0)
    }
    use crate::error;
    use crate::trial::TrialMeta;

    #[test]
    fn percentile_interpolates_like_numpy() {
        assert_eq!(super::percentile_sorted(&[1.0, 2.0, 3.0], 50.0), 2.0);
        assert_eq!(super::percentile_sorted(&[1.0, 2.0, 3.0, 4.0], 50.0), 2.5);
        assert_eq!(super::percentile_sorted(&[10.0], 50.0), 10.0);
        // 25th percentile of [1,2,3,4,5] is 2.0 (rank = 1.0).
        assert_eq!(
            super::percentile_sorted(&[1.0, 2.0, 3.0, 4.0, 5.0], 25.0),
            2.0
        );
    }

    /// A minimizing and a maximizing study prune *opposite* trials on the same
    /// curves — the direction-awareness requirement.
    #[test]
    fn direction_decides_which_side_is_pruned() {
        // Five completed trials with value 0.5 at step 1.
        let curves: Vec<FrozenTrial> = (0..5).map(|n| completed(n, &[(1, 0.5)])).collect();

        let mut min_view = view(Direction::Minimize);
        let mut max_view = view(Direction::Maximize);
        for trial in &curves {
            min_view.upsert(trial.clone());
            max_view.upsert(trial.clone());
        }
        let pruner = MedianPruner::new().with_startup_trials(5);

        // A worse-for-minimize (higher) value at step 1: pruned when minimizing,
        // kept when maximizing.
        assert_eq!(
            pruner.on_report(&min_view, &meta(), 1, &[0.9]).unwrap(),
            Decision::Prune
        );
        assert_eq!(
            pruner.on_report(&max_view, &meta(), 1, &[0.9]).unwrap(),
            Decision::Continue
        );

        // A better-for-minimize (lower) value: the opposite.
        assert_eq!(
            pruner.on_report(&min_view, &meta(), 1, &[0.1]).unwrap(),
            Decision::Continue
        );
        assert_eq!(
            pruner.on_report(&max_view, &meta(), 1, &[0.1]).unwrap(),
            Decision::Prune
        );
    }

    #[test]
    fn warmup_guards_delay_pruning() {
        let mut v = view(Direction::Minimize);
        for n in 0..3 {
            v.upsert(completed(n, &[(1, 0.5)]));
        }
        // Only 3 completed trials, startup requires 5: a clearly-worse value is
        // still not pruned.
        let pruner = MedianPruner::new().with_startup_trials(5);
        assert_eq!(
            pruner.on_report(&v, &meta(), 1, &[9.0]).unwrap(),
            Decision::Continue
        );

        // Enough trials now, but the step is below the warmup: still no pruning.
        for n in 3..6 {
            v.upsert(completed(n, &[(1, 0.5), (2, 0.5)]));
        }
        let warm = MedianPruner::new()
            .with_startup_trials(5)
            .with_warmup_steps(2);
        assert_eq!(
            warm.on_report(&v, &meta(), 1, &[9.0]).unwrap(),
            Decision::Continue,
            "below warmup step"
        );
        assert_eq!(
            warm.on_report(&v, &meta(), 2, &[9.0]).unwrap(),
            Decision::Prune,
            "at warmup step"
        );
    }

    /// The variance-aware variant does not prune a trial that is only within
    /// noise of the median, but does prune one far outside it.
    #[test]
    fn variance_aware_ignores_within_noise_gaps() {
        let mut v = view(Direction::Minimize);
        // Noisy competitors around ~0.5 at step 1: values 0.30..0.70.
        for (n, value) in [0.30, 0.40, 0.50, 0.60, 0.70].into_iter().enumerate() {
            v.upsert(completed(n as u64, &[(1, value)]));
        }
        let pruner = MedianPruner::new_with_variance_aware().with_startup_trials(5);
        // Median is 0.50; std of {0.3,0.4,0.5,0.6,0.7} is ~0.1414. A value of
        // 0.62 is worse than the median by 0.12 < std -> within noise, keep.
        assert_eq!(
            pruner.on_report(&v, &meta(), 1, &[0.62]).unwrap(),
            Decision::Continue
        );
        // A value of 0.90 is worse by 0.40 > std -> prune.
        assert_eq!(
            pruner.on_report(&v, &meta(), 1, &[0.90]).unwrap(),
            Decision::Prune
        );
        // The plain median, by contrast, prunes the 0.62 trial (worse than 0.50).
        let plain = MedianPruner::new().with_startup_trials(5);
        assert_eq!(
            plain.on_report(&v, &meta(), 1, &[0.62]).unwrap(),
            Decision::Prune
        );
    }

    #[test]
    fn variance_aware_accepts_an_iqr_measure() {
        let mut v = view(Direction::Minimize);
        for (n, value) in [0.30, 0.40, 0.50, 0.60, 0.70].into_iter().enumerate() {
            v.upsert(completed(n as u64, &[(1, value)]));
        }
        // IQR of {.3,.4,.5,.6,.7} = P75 - P25 = 0.6 - 0.4 = 0.2.
        let pruner = MedianPruner::new_with_variance_aware()
            .with_dispersion(Dispersion::Iqr)
            .with_startup_trials(5);
        // Worse by 0.15 < IQR 0.2 -> keep; worse by 0.30 > 0.2 -> prune.
        assert_eq!(
            pruner.on_report(&v, &meta(), 1, &[0.65]).unwrap(),
            Decision::Continue
        );
        assert_eq!(
            pruner.on_report(&v, &meta(), 1, &[0.80]).unwrap(),
            Decision::Prune
        );
    }

    #[test]
    fn equal_reference_gap_does_not_prune() {
        let study = view_with_competitors(&[0.5]);
        let pruner = MedianPruner::new().with_startup_trials(0);

        assert_eq!(
            pruner.on_report(&study, &meta(), 1, &[0.5]).unwrap(),
            Decision::Continue
        );
    }

    #[test]
    fn two_competitors_are_enough_for_variance_aware_pruning() {
        let study = view_with_competitors(&[0.0, 10.0]);
        let pruner = MedianPruner::new_with_variance_aware().with_startup_trials(0);

        assert_eq!(
            pruner.on_report(&study, &meta(), 1, &[20.0]).unwrap(),
            Decision::Prune
        );
    }

    #[test]
    fn gap_equal_to_kappa_spread_does_not_prune() {
        let study = view_with_competitors(&[0.0, 2.0]);
        let pruner = MedianPruner::new_with_variance_aware().with_startup_trials(0);

        assert_eq!(
            pruner.on_report(&study, &meta(), 1, &[2.0]).unwrap(),
            Decision::Continue
        );
    }

    #[test]
    fn degenerate_inputs_are_clean() {
        let pruner = MedianPruner::new()
            .with_startup_trials(0)
            .with_min_trials(1);
        // Empty history: no competitors, nothing to compare against.
        assert_eq!(
            pruner
                .on_report(&view(Direction::Minimize), &meta(), 5, &[1.0])
                .unwrap(),
            Decision::Continue
        );
        // A NaN report is not pruned (Optuna's median leaves it; ASHA is what
        // prunes divergence).
        let mut v = view(Direction::Minimize);
        for n in 0..5 {
            v.upsert(completed(n, &[(1, 0.5)]));
        }
        assert_eq!(
            pruner.on_report(&v, &meta(), 1, &[f64::NAN]).unwrap(),
            Decision::Continue
        );
        // Empty values slice: nothing to compare.
        assert_eq!(
            pruner.on_report(&v, &meta(), 1, &[]).unwrap(),
            Decision::Continue
        );
        // Multi-objective: never prunes.
        let mut multi = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
        multi.upsert(completed(0, &[(1, 0.5)]));
        assert_eq!(
            pruner.on_report(&multi, &meta(), 1, &[9.0, 9.0]).unwrap(),
            Decision::Continue
        );
    }

    #[test]
    fn percentile_constructor_rejects_out_of_range() {
        let _ = MedianPruner::try_new_with_percentile(0.0)
            .expect_err("zero percentile must be rejected");
        let _ = MedianPruner::try_new_with_percentile(100.0)
            .expect_err("100th percentile must be rejected");
        let _ = MedianPruner::try_new_with_percentile(f64::NAN)
            .expect_err("NaN percentile must be rejected");
        let _ = MedianPruner::try_new_with_percentile(f64::INFINITY)
            .expect_err("infinite percentile must be rejected");
        MedianPruner::try_new_with_percentile(25.0).expect("valid percentile must be accepted");
        assert!(MedianPruner::new().state().unwrap().is_none());
    }

    #[test]
    fn invalid_median_configuration_is_rejected_at_report() {
        let view = view(Direction::Minimize);
        for pruner in [
            MedianPruner::new().with_kappa(f64::NAN),
            MedianPruner::new().with_kappa(-1.0),
            MedianPruner::new().with_kappa(f64::INFINITY),
            MedianPruner::new().with_min_trials(0),
            MedianPruner::new().with_objective(1),
        ] {
            let _ = pruner
                .on_report(&view, &meta(), 1, &[0.5])
                .expect_err("invalid report must be rejected");
        }

        // Zero startup and warmup steps remain intentional, valid settings.
        MedianPruner::new()
            .with_startup_trials(0)
            .with_warmup_steps(0)
            .on_report(&view, &meta(), 1, &[0.5])
            .expect("zero startup and warmup steps are valid");
    }

    /// End to end: median pruning flows through the loop, a pruned trial adopts
    /// its last intermediate, and the same seed prunes the same trials.
    #[test]
    fn median_prunes_through_the_loop_deterministically() {
        use crate::clock::ManualClock;
        use crate::objective::{Outcome, TrialCtx};
        use crate::space::Scale;
        use crate::study::{Budget, Study, StudyConfig};
        use std::sync::Arc;

        let run = |seed: u64| -> Vec<(u64, TrialState, Option<f64>)> {
            let study = Study::builder()
                .clock(Arc::new(ManualClock::new(0)))
                .scheduler(Arc::new(MedianPruner::new().with_startup_trials(5)))
                .budget(Budget::new_with_trials(30))
                .create(StudyConfig::new("median-e2e").with_seed(seed))
                .unwrap();
            study
                .optimize(|ctx: &mut TrialCtx<'_>| -> error::Result<Outcome> {
                    let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                    for step in 1..=5_u64 {
                        ctx.report(step, &[x])?;
                    }
                    Ok(x.into())
                })
                .unwrap();
            let view = study.view().unwrap();
            view.all()
                .map(|t| (t.number.get(), t.state, t.single_objective_value()))
                .collect()
        };

        let first = run(55);
        assert_eq!(first, run(55), "same seed prunes the same trials");
        let pruned: Vec<_> = first
            .iter()
            .filter(|(_, state, _)| *state == TrialState::Pruned)
            .collect();
        assert!(!pruned.is_empty(), "median should prune weak trials");
        // A pruned trial adopts its last intermediate (the flat curve's value),
        // so its objective value is present, not None.
        for (_, _, value) in pruned {
            assert!(
                value.is_some(),
                "a pruned trial keeps its last intermediate"
            );
        }
    }
}
