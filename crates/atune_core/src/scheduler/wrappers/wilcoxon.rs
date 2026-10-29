//! The in-house Wilcoxon signed-rank statistic and the [`WilcoxonPruner`]
//! built on it.

use crate::error::{Error, Result};
use crate::id::TrialId;
use crate::sampler::tpe::math;
use crate::scheduler::rung;
use crate::scheduler::{Command, Decision, Scheduler, SchedulerState};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialMeta};
use std::collections::BTreeMap;
use std::sync::Mutex;

// ---------------------------------------------------------------- Wilcoxon math

/// The result of a paired Wilcoxon signed-rank test over a set of differences.
///
/// `w_plus + w_minus` is the total rank sum `n(n+1)/2` over the `pairs` non-zero
/// differences; the smaller of the two is the classical statistic
/// [`statistic`](WilcoxonReport::statistic). One-sided significance for
/// "candidate systematically worse" is [`one_sided_p`](WilcoxonReport::one_sided_p),
/// via the tie-corrected, continuity-corrected normal approximation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilcoxonReport {
    /// The sum of ranks of the **positive** differences.
    pub w_plus: f64,
    /// The sum of ranks of the **negative** differences.
    pub w_minus: f64,
    /// The number of non-zero, finite differences that were ranked.
    pub pairs: usize,
    /// The tie-correction term `Σ(tⱼ³ − tⱼ)` over tie groups of size `tⱼ`.
    tie_term: f64,
}

impl WilcoxonReport {
    /// The classical statistic `W = min(W⁺, W⁻)`.
    #[must_use]
    pub fn statistic(&self) -> f64 {
        self.w_plus.min(self.w_minus)
    }

    /// The null mean of `W⁺` (and of `W⁻`), `n(n+1)/4`.
    fn mean(&self) -> f64 {
        let n = count(self.pairs);
        n * (n + 1.0) / 4.0
    }

    /// The null variance under the normal approximation, tie-corrected.
    fn variance(&self) -> f64 {
        let n = count(self.pairs);
        n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - self.tie_term / 48.0
    }

    /// The one-sided `p`-value that the candidate is **worse** than the baseline.
    ///
    /// `positive_is_worse` says which sign of difference counts as "worse": for a
    /// minimizing study a positive `candidate − incumbent` (candidate larger)
    /// is worse, so pass `true`; for a maximizing study, `false`. The test is the
    /// upper tail of the corresponding rank sum with a continuity correction; a
    /// degenerate sample (no variance) returns `1.0` (no evidence).
    #[must_use]
    pub fn one_sided_p(&self, positive_is_worse: bool) -> f64 {
        let variance = self.variance();
        if variance > 0.0 {
            let w_worse = if positive_is_worse {
                self.w_plus
            } else {
                self.w_minus
            };
            let z = (w_worse - self.mean() - 0.5) / variance.sqrt();
            1.0 - normal_cdf(z)
        } else {
            // A degenerate sample (no ranks, or fully tied) carries no evidence.
            1.0
        }
    }
}

/// The paired Wilcoxon signed-rank statistic of a set of `differences`.
///
/// Zero and non-finite differences are dropped (the standard Pratt-free
/// treatment of ties-at-zero); the absolute values of the rest are ranked with
/// **average ranks** for ties, and the ranks are summed by sign into `W⁺`/`W⁻`.
/// The tie structure is retained so [`WilcoxonReport::one_sided_p`] can correct
/// the variance.
///
/// ```
/// use atune_core::scheduler::wilcoxon_signed_rank;
///
/// // Differences with distinct magnitudes 0.1..0.9; two are negative (0.1, 0.2).
/// let d = [0.5, 0.7, -0.2, 0.9, 0.3, -0.1, 0.4, 0.8];
/// let report = wilcoxon_signed_rank(&d);
/// assert_eq!(report.pairs, 8);
/// assert_eq!(report.w_minus, 3.0); // ranks 1 + 2 of the two negatives
/// assert_eq!(report.w_plus, 33.0); // 36 total − 3
/// ```
#[must_use]
pub fn wilcoxon_signed_rank(differences: &[f64]) -> WilcoxonReport {
    // Keep finite, non-zero differences as (magnitude, is_positive).
    let mut mags: Vec<(f64, bool)> = differences
        .iter()
        .filter(|d| d.is_finite() && **d != 0.0)
        .map(|&d| (d.abs(), d > 0.0))
        .collect();
    mags.sort_by(|a, b| a.0.total_cmp(&b.0));

    let n = mags.len();
    let mut w_plus = 0.0;
    let mut w_minus = 0.0;
    let mut tie_term = 0.0;
    let mut i = 0;
    while i < n {
        // A run of equal magnitudes shares an average rank.
        let mut j = i + 1;
        while j < n && mags[j].0.total_cmp(&mags[i].0) == core::cmp::Ordering::Equal {
            j += 1;
        }
        // 1-based ranks i+1 .. j inclusive; their average is ((i+1)+j)/2.
        let avg_rank = count((i + 1) + j) / 2.0;
        for &(_, positive) in &mags[i..j] {
            if positive {
                w_plus += avg_rank;
            } else {
                w_minus += avg_rank;
            }
        }
        let group = j - i;
        if group > 1 {
            let t = count(group);
            tie_term += t * t * t - t;
        }
        i = j;
    }

    WilcoxonReport {
        w_plus,
        w_minus,
        pairs: n,
        tie_term,
    }
}

/// Whether `candidate` is significantly worse than `incumbent` under a paired
/// signed-rank test at level `alpha`, requiring at least `min_pairs` effective
/// (non-zero) pairs.
///
/// The two slices are paired positionally (element *i* against element *i*),
/// truncated to the shorter one. This is the honest home of a **fan-level**
/// statistical prune: pass a candidate trial's per-seed tune column and the
/// incumbent's — read through
/// [`Study::trial_fan`](crate::study::Study::trial_fan) — and, because
/// [`Paired`](crate::seed_protocol::Pairing::Paired) common-random-numbers give
/// replicate *j* the same seed in both trials, element *j* of each column is a
/// genuine matched pair, which is precisely what the signed-rank test assumes.
///
/// With fewer than `min_pairs` differences it returns `false` (never enough
/// evidence to prune).
///
/// # Errors
///
/// [`Error::InvalidSpace`] if `alpha` is not in the open interval `(0, 1)`
/// (`NaN` included): at `alpha <= 0` no `p`-value could fall below it, and at
/// `alpha >= 1` almost every one would.
pub fn wilcoxon_worse(
    candidate: &[f64],
    incumbent: &[f64],
    direction: Direction,
    alpha: f64,
    min_pairs: usize,
) -> Result<bool> {
    validate_alpha(alpha)?;
    let differences: Vec<f64> = candidate
        .iter()
        .zip(incumbent)
        .map(|(c, i)| c - i)
        .collect();
    let report = wilcoxon_signed_rank(&differences);
    if report.pairs < min_pairs {
        return Ok(false);
    }
    let positive_is_worse = matches!(direction, Direction::Minimize);
    Ok(report.one_sided_p(positive_is_worse) < alpha)
}

/// Checks a significance level against the open interval `(0, 1)`; `NaN` fails
/// both comparisons and is refused with the rest.
fn validate_alpha(alpha: f64) -> Result<()> {
    if alpha > 0.0 && alpha < 1.0 {
        Ok(())
    } else {
        Err(Error::InvalidSpace(format!(
            "Wilcoxon alpha must be in the open interval (0, 1), got {alpha}"
        )))
    }
}

/// The count `n` as an `f64`; a sample count is tiny, far inside the exact range.
#[expect(
    clippy::cast_precision_loss,
    reason = "a paired-sample count is small, well within f64's exact-integer range"
)]
fn count(n: usize) -> f64 {
    n as f64
}

/// The standard normal CDF via TPE's Abramowitz & Stegun 7.1.26 error function
/// (absolute error < 1.5e-7 — ample for a `p`-value threshold).
pub(super) fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + math::erf(z / core::f64::consts::SQRT_2))
}

// ---------------------------------------------------------------- WilcoxonPruner

/// The default significance level for [`WilcoxonPruner`].
pub const DEFAULT_ALPHA: f64 = 0.05;

/// The default minimum number of paired reports before [`WilcoxonPruner`] will
/// prune.
pub const DEFAULT_MIN_PAIRS: usize = 5;

/// A statistical pruner: prune a trial that is significantly worse than the
/// incumbent under a paired Wilcoxon signed-rank test.
///
/// On each report the trial's values so far (tracked per trial) are paired,
/// step-by-step, against the best completed trial's values at the same steps,
/// and the trial is pruned when [`wilcoxon_worse`] says it is significantly worse
/// at level [`alpha`](WilcoxonPruner::with_alpha). It expects each reported step
/// to be an **independent, comparable sub-evaluation** — a problem instance, a
/// held-out episode reported inline — not a point on a monotone learning curve;
/// for curves use [`AshaPruner`](super::AshaPruner) or
/// [`MedianPruner`](super::MedianPruner).
///
/// # Fanned vs single-seed — what this scheduler actually sees
///
/// The design imagines a Wilcoxon prune over a **fan's per-seed samples**
/// ([multi-seed protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)).
/// In a **single-seed** study the objective
/// streams a value per report, so the per-report paired test above is honestly
/// wired. In a **multi-seed fan** study the loop captures each replicate's
/// reports and, after all replicates finish, sends one deterministic aggregate
/// per aligned step to the scheduler. A decision applies to the whole fan, so
/// a per-replicate or partially evaluated mid-fan prune remains impossible.
/// The finishing
/// trial's fan *is* visible at [`on_trial_end`](Scheduler::on_trial_end) (its
/// [`replicates`](FrozenTrial::replicates) are populated for a fanned study),
/// but the *other* trials in the [`StudyView`] still have empty `replicates`, so
/// a between-trials fan comparison (this trial's fan against an incumbent's)
/// remains a caller-side operation: read both fans through
/// [`Study::trial_fan`](crate::study::Study::trial_fan) and call
/// [`wilcoxon_worse`] (the fan's paired common-random-numbers seeds are exactly
/// the matched structure that free function wants).
///
/// # Why it tracks per-trial state
///
/// The frozen seam hands [`on_report`](Scheduler::on_report) the ask-time
/// [`StudyView`] (which does **not** contain the reporting trial) and no storage
/// handle, so the trial's own earlier reports are nowhere to be read. The pruner
/// therefore keeps a small per-trial list of `(step, value)` behind a mutex,
/// appended as reports arrive and discarded on
/// [`on_trial_end`](Scheduler::on_trial_end). This is transient live-run
/// bookkeeping, not study state — [`state`](Scheduler::state) is `None` and the
/// list is rebuilt from the reports on a resume.
///
/// # Multi-objective / determinism
///
/// Never prunes a multi-objective study (no single "worse"). The decision reads
/// the ask-time incumbent, so it is **replayable, not pre-determined** under
/// parallelism ([where determinism
/// stops](https://andrejorsula.github.io/atune/latest/concepts/determinism/));
/// single-worker with a fixed seed is reproducible.
pub struct WilcoxonPruner {
    /// Significance level.
    alpha: f64,
    /// Minimum paired reports before a prune may fire.
    min_pairs: usize,
    /// Which objective dimension to gate on.
    obj: usize,
    /// Per-trial `(step, value)` history — transient live-run bookkeeping.
    tracked: Mutex<BTreeMap<TrialId, Vec<(u64, f64)>>>,
}

impl core::fmt::Debug for WilcoxonPruner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WilcoxonPruner")
            .field("alpha", &self.alpha)
            .field("min_pairs", &self.min_pairs)
            .field("obj", &self.obj)
            .finish_non_exhaustive()
    }
}

impl Default for WilcoxonPruner {
    /// [`DEFAULT_ALPHA`] and [`DEFAULT_MIN_PAIRS`].
    fn default() -> Self {
        Self::new()
    }
}

impl WilcoxonPruner {
    /// A pruner at [`DEFAULT_ALPHA`] with [`DEFAULT_MIN_PAIRS`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            alpha: DEFAULT_ALPHA,
            min_pairs: DEFAULT_MIN_PAIRS,
            obj: 0,
            tracked: Mutex::new(BTreeMap::new()),
        }
    }

    /// Sets the significance level (smaller = more conservative, prunes less).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `alpha` is not in the open interval `(0, 1)`
    /// (`NaN` included). The level is checked here, once, so a pruner that
    /// exists always holds a usable one.
    pub fn with_alpha(mut self, alpha: f64) -> Result<Self> {
        validate_alpha(alpha)?;
        self.alpha = alpha;
        Ok(self)
    }

    /// Sets the minimum number of paired reports before a prune may fire.
    #[must_use]
    pub fn with_min_pairs(mut self, min_pairs: usize) -> Self {
        self.min_pairs = min_pairs;
        self
    }

    /// Selects which objective dimension to gate on (default `0`).
    #[must_use]
    pub fn with_objective(mut self, objective_index: usize) -> Self {
        self.obj = objective_index;
        self
    }

    /// Appends `(step, value)` to the trial's tracked history and returns the
    /// whole history so far.
    fn record(&self, trial: TrialId, step: u64, value: f64) -> Result<Vec<(u64, f64)>> {
        let mut tracked = self
            .tracked
            .lock()
            .map_err(|_| Error::Scheduler("Wilcoxon history mutex is poisoned".into()))?;
        let history = tracked.entry(trial).or_default();
        // Reports are keyed by step: overwrite in place, matching storage.
        if let Some(slot) = history.iter_mut().find(|(s, _)| *s == step) {
            slot.1 = value;
        } else {
            history.push((step, value));
        }
        Ok(history.clone())
    }
}

impl Scheduler for WilcoxonPruner {
    fn fan_report_mode(&self) -> super::FanReportMode {
        super::FanReportMode::AlignedAggregate
    }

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
        let history = self.record(trial.id, step, value)?;

        // The incumbent: the best completed trial (a full curve to pair against).
        let Some(incumbent) = best_completed(study, *direction, self.obj) else {
            return Ok(Decision::Continue);
        };

        // Pair the candidate's reports against the incumbent's at the same steps.
        let mut candidate_samples = Vec::new();
        let mut incumbent_samples = Vec::new();
        for &(reported_step, candidate_value) in &history {
            if let Some(incumbent_value) = rung::value_at_step(incumbent, reported_step, self.obj) {
                candidate_samples.push(candidate_value);
                incumbent_samples.push(incumbent_value);
            }
        }

        // `alpha` was validated by `with_alpha` (or is the default), so this
        // cannot fail; the `?` keeps that a contract rather than an unwrap.
        if wilcoxon_worse(
            &candidate_samples,
            &incumbent_samples,
            *direction,
            self.alpha,
            self.min_pairs,
        )? {
            Ok(Decision::Prune)
        } else {
            Ok(Decision::Continue)
        }
    }

    /// Discards the finished trial's tracked history.
    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        if let Ok(mut tracked) = self.tracked.lock() {
            tracked.remove(&trial.id);
        }
        Ok(Vec::new())
    }

    /// `None`: the per-trial history is transient live-run bookkeeping, not
    /// persistent study state.
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }
}

/// The best completed trial by `direction` on objective `obj`, ignoring NaN.
fn best_completed(view: &StudyView, direction: Direction, obj: usize) -> Option<&FrozenTrial> {
    let mut best: Option<(&FrozenTrial, f64)> = None;
    for trial in view.completed() {
        let Some(value) = trial.objective_value().and_then(|v| v.get(obj).copied()) else {
            continue;
        };
        if value.is_nan() {
            continue;
        }
        let better = best.is_none_or(|(_, incumbent)| direction.is_better(value, incumbent));
        if better {
            best = Some((trial, value));
        }
    }
    best.map(|(trial, _)| trial)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id::{StudyId, TrialNumber};

    #[test]
    fn poisoned_history_refuses_reports_without_changing_no_op_paths() {
        let pruner = WilcoxonPruner::new();
        let reportable = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
        let multi_objective = StudyView::new(
            StudyId::new(1),
            vec![Direction::Minimize, Direction::Maximize],
            None,
        );
        let trial = TrialMeta::new(TrialId::new(2), TrialNumber::new(0), 0);

        std::thread::scope(|scope| {
            let poisoner = scope.spawn(|| {
                let _guard = pruner.tracked.lock().unwrap();
                panic!("poison Wilcoxon history");
            });
            assert!(poisoner.join().is_err());
        });

        assert_eq!(
            pruner.on_report(&reportable, &trial, 0, &[]).unwrap(),
            Decision::Continue,
            "a report with no selected value does not need history"
        );
        assert_eq!(
            pruner
                .on_report(&multi_objective, &trial, 0, &[1.0, 2.0])
                .unwrap(),
            Decision::Continue,
            "a multi-objective report does not need history"
        );
        for _ in 0..2 {
            assert!(matches!(
                pruner.on_report(&reportable, &trial, 0, &[1.0]),
                Err(Error::Scheduler(message)) if message == "Wilcoxon history mutex is poisoned"
            ));
        }

        let healthy = WilcoxonPruner::new();
        assert_eq!(
            healthy.on_report(&reportable, &trial, 2, &[2.0]).unwrap(),
            Decision::Continue
        );
        assert_eq!(
            healthy.on_report(&reportable, &trial, 1, &[1.0]).unwrap(),
            Decision::Continue
        );
        assert_eq!(
            healthy.tracked.lock().unwrap().get(&trial.id),
            Some(&vec![(2, 2.0), (1, 1.0)])
        );
    }
}
