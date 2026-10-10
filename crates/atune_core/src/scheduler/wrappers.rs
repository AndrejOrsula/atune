//! Scheduler decorators and the in-house Wilcoxon signed-rank pruner.
//!
//! Two things live here:
//!
//! - [`Patient`] — a decorator over *any* [`Scheduler`] that refuses to let the
//!   inner one prune until a trial has gone `patience` reports without improving
//!   its own best. It dampens the noisy early pruning that hurts RL curves.
//! - [`WilcoxonPruner`] — a statistical pruner built on the in-house
//!   [`wilcoxon_signed_rank`] statistic. It prunes a trial that is *significantly
//!   worse* than the incumbent under a paired signed-rank test.
//!
//! # What a scheduler can actually see — fanned vs single-seed (read this)
//!
//! The design imagines a Wilcoxon prune "over a fan's per-seed samples".
//! The frozen seams expose aligned aggregate reports during a fan, but not the
//! individual replicate samples at each decision point:
//!
//! - **Single-seed study.** The objective streams a value per report; the
//!   scheduler's [`on_report`](Scheduler::on_report) is called for each. So a
//!   *per-report* paired test against the incumbent's values at the same steps
//!   is honestly wired — and that is exactly what [`WilcoxonPruner`] does. Use it
//!   when each reported step is an **independent, comparable sub-evaluation** (a
//!   problem instance, a held-out episode reported inline), not a point on a
//!   monotone learning curve — for curves use [`AshaPruner`](super::AshaPruner)
//!   or [`MedianPruner`](super::MedianPruner).
//! - **Multi-seed fan study.** During a fan the loop captures each replicate's
//!   reports, verifies identical step sets and arities, then sends one
//!   deterministic aggregate per aligned step to
//!   [`on_report`](Scheduler::on_report). A decision applies to the whole fan;
//!   a per-replicate or partially evaluated mid-fan Wilcoxon prune is therefore
//!   not possible. The loop
//!   *does* hand [`on_trial_end`](Scheduler::on_trial_end) the finishing trial's
//!   fan — its per-seed [`replicates`](FrozenTrial::replicates) are populated for
//!   a fanned study — so a scheduler can read the just-finished trial's per-seed
//!   samples through the seam. What it still cannot read there is *another*
//!   trial's fan: the [`StudyView`] stays fan-agnostic, so every other trial in
//!   it has an empty `replicates`. A between-trials fan comparison (this trial's
//!   fan against an incumbent's) therefore remains a caller-side operation:
//!   read both fans through [`Study::trial_fan`](crate::study::Study::trial_fan)
//!   and call [`wilcoxon_worse`]. The fan's paired common-random-numbers seeds
//!   (replicate *j* shares a seed across trials) are exactly the paired structure
//!   the signed-rank test wants — see the free function's docs.

use super::forwarding::SchedulerForwarder;
use super::rung::value_at_step;
use super::{Command, Decision, Scheduler, SchedulerState, ScriptedSchedulerCapability};
use crate::error::{Error, Result};
use crate::id::TrialId;
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialMeta};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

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
#[must_use]
pub fn wilcoxon_worse(
    candidate: &[f64],
    incumbent: &[f64],
    direction: Direction,
    alpha: f64,
    min_pairs: usize,
) -> bool {
    let differences: Vec<f64> = candidate
        .iter()
        .zip(incumbent)
        .map(|(c, i)| c - i)
        .collect();
    let report = wilcoxon_signed_rank(&differences);
    if report.pairs < min_pairs {
        return false;
    }
    let positive_is_worse = matches!(direction, Direction::Minimize);
    report.one_sided_p(positive_is_worse) < alpha
}

/// The count `n` as an `f64`; a sample count is tiny, far inside the exact range.
#[expect(
    clippy::cast_precision_loss,
    reason = "a paired-sample count is small, well within f64's exact-integer range"
)]
fn count(n: usize) -> f64 {
    n as f64
}

/// The standard normal CDF via the Abramowitz & Stegun 7.1.26 error function
/// (absolute error < 1.5e-7 — ample for a `p`-value threshold).
fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf(z / core::f64::consts::SQRT_2))
}

/// The error function, Abramowitz & Stegun 7.1.26.
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-x * x).exp())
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
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Sets the minimum number of paired reports before a prune may fire.
    #[must_use]
    pub fn with_min_pairs(mut self, min_pairs: usize) -> Self {
        self.min_pairs = min_pairs;
        self
    }

    /// Selects which objective dimension to gate on (default `0`).
    #[must_use]
    pub fn with_objective(mut self, obj: usize) -> Self {
        self.obj = obj;
        self
    }

    /// Appends `(step, value)` to the trial's tracked history and returns the
    /// whole history so far. A poisoned lock degrades to "just this report".
    fn record(&self, trial: TrialId, step: u64, value: f64) -> Vec<(u64, f64)> {
        let Ok(mut tracked) = self.tracked.lock() else {
            return vec![(step, value)];
        };
        let history = tracked.entry(trial).or_default();
        // Reports are keyed by step: overwrite in place, matching storage.
        if let Some(slot) = history.iter_mut().find(|(s, _)| *s == step) {
            slot.1 = value;
        } else {
            history.push((step, value));
        }
        history.clone()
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
        let history = self.record(trial.id, step, value);

        // The incumbent: the best completed trial (a full curve to pair against).
        let Some(incumbent) = best_completed(study, *direction, self.obj) else {
            return Ok(Decision::Continue);
        };

        // Pair the candidate's reports against the incumbent's at the same steps.
        let mut candidate_samples = Vec::new();
        let mut incumbent_samples = Vec::new();
        for &(reported_step, candidate_value) in &history {
            if let Some(incumbent_value) = value_at_step(incumbent, reported_step, self.obj) {
                candidate_samples.push(candidate_value);
                incumbent_samples.push(incumbent_value);
            }
        }

        if wilcoxon_worse(
            &candidate_samples,
            &incumbent_samples,
            *direction,
            self.alpha,
            self.min_pairs,
        ) {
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
        let better = match best {
            None => true,
            Some((_, incumbent)) => direction.is_better(value, incumbent),
        };
        if better {
            best = Some((trial, value));
        }
    }
    best.map(|(trial, _)| trial)
}

// -------------------------------------------------------------------- Patient

/// A per-trial improvement tracker for [`Patient`].
#[derive(Debug, Clone, Copy)]
struct PatientTracker {
    /// The best objective value the trial has reported so far.
    best: f64,
    /// Consecutive reports since the last improvement.
    stale: u32,
}

/// A decorator that delays an inner scheduler's prune until a trial has stopped
/// improving.
///
/// It forwards every call to the wrapped [`Scheduler`], with one change: an inner
/// [`Decision::Prune`] is **suppressed** (turned into [`Decision::Continue`])
/// until the trial has gone `patience` consecutive reports without improving its
/// own best objective value. `Pause`, `Fork` and `Continue` pass through
/// untouched, as does everything from [`on_trial_end`](Scheduler::on_trial_end)
/// and [`state`](Scheduler::state) (Patient adds no persistent state of its own).
///
/// This dampens the failure mode the design warns about — a noisy RL curve that
/// dips for one report and is pruned by an over-eager inner rule even though it
/// was about to recover ([prune and
/// schedule](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)). Compose it over any
/// pruner: `Patient::new(3, Arc::new(AshaPruner::new(1, 27, 3)?))`.
///
/// # Why it tracks per-trial state
///
/// "Improving its own best" needs the trial's own report history, which the
/// ask-time [`StudyView`] does not contain (the reporting trial is not in it) and
/// which no storage handle is offered for. Patient therefore keeps a tiny
/// `{best, stale}` record per live trial behind a mutex, cleared on
/// [`on_trial_end`](Scheduler::on_trial_end) — transient bookkeeping, not study
/// state.
///
/// # Determinism
///
/// The improvement count is a deterministic function of the trial's own reports
/// (which arrive in order on one worker); the inner decision carries whatever
/// determinism the inner scheduler has. Replayable, not pre-determined, under
/// parallelism.
pub struct Patient {
    /// Consecutive non-improving reports required before an inner prune is
    /// honored.
    patience: u32,
    /// Which objective dimension defines "improvement".
    obj: usize,
    /// The wrapped scheduler.
    inner: SchedulerForwarder,
    /// Per-trial improvement trackers — transient live-run bookkeeping.
    trackers: Mutex<BTreeMap<TrialId, PatientTracker>>,
}

impl core::fmt::Debug for Patient {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Patient")
            .field("patience", &self.patience)
            .field("obj", &self.obj)
            .finish_non_exhaustive()
    }
}

impl Patient {
    /// Wraps `inner`, honoring its prunes only after `patience` non-improving
    /// reports.
    #[must_use]
    pub fn new(patience: u32, inner: Arc<dyn Scheduler>) -> Self {
        Self {
            patience,
            obj: 0,
            inner: SchedulerForwarder::new(inner),
            trackers: Mutex::new(BTreeMap::new()),
        }
    }

    /// Selects which objective dimension defines "improvement" (default `0`).
    #[must_use]
    pub fn with_objective(mut self, obj: usize) -> Self {
        self.obj = obj;
        self
    }

    /// Updates the trial's tracker with `value` and returns its staleness — the
    /// number of consecutive reports without a new best.
    ///
    /// A poisoned lock degrades to `0` (fully patient — never let the inner
    /// prune), which is the safe direction.
    fn observe(&self, trial: TrialId, value: f64, direction: Direction) -> u32 {
        let Ok(mut trackers) = self.trackers.lock() else {
            return 0;
        };
        let tracker = trackers.entry(trial).or_insert(PatientTracker {
            best: direction.worst_value(),
            stale: 0,
        });
        if direction.is_better(value, tracker.best) {
            tracker.best = value;
            tracker.stale = 0;
        } else {
            tracker.stale = tracker.stale.saturating_add(1);
        }
        tracker.stale
    }

    /// Resolves the configured objective against the report's declared shape.
    ///
    /// Patient cannot validate the selector in `with_objective` because the
    /// study's objective count is supplied only at the scheduler seam. Fail
    /// closed here instead of silently tracking objective zero or pretending a
    /// missing selected value was a valid report.
    fn selected_value(&self, study: &StudyView, values: &[f64]) -> Result<(Direction, f64)> {
        let direction =
            study
                .directions()
                .get(self.obj)
                .copied()
                .ok_or_else(|| Error::OutOfRange {
                    param: "objective".to_owned(),
                    detail: format!(
                        "study has {} objective(s); requested objective index {}",
                        study.directions().len(),
                        self.obj
                    ),
                })?;
        let value = values
            .get(self.obj)
            .copied()
            .ok_or_else(|| Error::OutOfRange {
                param: "objective".to_owned(),
                detail: format!(
                    "report has {} objective value(s); requested objective index {}",
                    values.len(),
                    self.obj
                ),
            })?;
        Ok((direction, value))
    }
}

impl Scheduler for Patient {
    fn scripted_capability(&self) -> ScriptedSchedulerCapability {
        ScriptedSchedulerCapability::Unsupported
    }

    fn fan_report_mode(&self) -> super::FanReportMode {
        self.inner.fan_report_mode()
    }

    fn population_report_mode(&self) -> super::PopulationReportMode {
        self.inner.population_report_mode()
    }

    fn on_population_report(
        &self,
        study: &StudyView,
        reports: &[super::PopulationReport],
    ) -> Result<Vec<super::PopulationDecision>> {
        let selected: Vec<_> = reports
            .iter()
            .map(|report| self.selected_value(study, &report.values))
            .collect::<Result<_>>()?;
        let mut decisions = self.inner.on_population_report(study, reports)?;
        if decisions.len() != reports.len() {
            return Err(Error::Scheduler(format!(
                "inner population scheduler returned {} decision(s) for {} report(s)",
                decisions.len(),
                reports.len()
            )));
        }
        for ((report, (direction, value)), response) in
            reports.iter().zip(selected).zip(&mut decisions)
        {
            let stale = self.observe(report.trial.id, value, direction);
            if response.decision == Decision::Prune && stale < self.patience {
                response.decision = Decision::Continue;
            }
        }
        Ok(decisions)
    }

    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        let (direction, value) = self.selected_value(study, values)?;
        let stale = self.observe(trial.id, value, direction);

        let decision = self.inner.on_report(study, trial, step, values)?;
        if decision == Decision::Prune && stale < self.patience {
            // The trial improved too recently — give it its patience.
            return Ok(Decision::Continue);
        }
        Ok(decision)
    }

    /// Forwards to the inner scheduler and clears the finished trial's tracker.
    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        if let Ok(mut trackers) = self.trackers.lock() {
            trackers.remove(&trial.id);
        }
        self.inner.on_trial_end(study, trial)
    }

    /// The inner scheduler's state — Patient adds none of its own.
    fn state(&self) -> Result<Option<SchedulerState>> {
        self.inner.state()
    }

    /// Forwards slot-driven wakeups without changing the inner scheduler's
    /// command semantics.
    fn resume_candidates(&self, study: &StudyView) -> Result<Vec<Command>> {
        self.inner.resume_candidates(study)
    }

    /// Restores the wrapped scheduler's state; Patient has no state of its own.
    fn restore_state(&self, blob: &SchedulerState) -> Result<()> {
        self.inner.restore_state(blob)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::{Patient, WilcoxonPruner, normal_cdf, wilcoxon_signed_rank, wilcoxon_worse};
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::{
        AshaPruner, Command, Decision, FanReportMode, FreezeThaw, NopScheduler, Scheduler,
        SchedulerState, ScriptedSchedulerCapability,
    };
    use crate::storage::StateBlob;
    use crate::study::{Direction, StudyView};
    use crate::trial::{FrozenTrial, TrialMeta, TrialState};
    use std::sync::{Arc, Mutex};

    const STUDY: StudyId = StudyId::new(1);

    fn meta(number: u64) -> TrialMeta {
        TrialMeta::derive(TrialId::new(number + 1), TrialNumber::new(number), 0)
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "test curves use small integer steps as exact floating-point exponents"
    )]
    fn pow3_curve(a: f64, alpha: f64, c: f64, steps: &[u64]) -> Vec<(u64, f64)> {
        steps
            .iter()
            .map(|&step| (step, c - a * (step as f64).powf(-alpha)))
            .collect()
    }

    fn paused(number: u64, curve: &[(u64, f64)]) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(100 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Paused;
        trial.intermediates = curve
            .iter()
            .map(|&(step, value)| (step, vec![value]))
            .collect();
        trial
    }

    // ---- the statistic, hand-computed --------------------------------------

    /// A textbook signed-rank example with distinct magnitudes.
    #[test]
    fn signed_rank_matches_a_hand_computed_example() {
        // |d| sorted: 0.1(-),0.2(-),0.3(+),0.4(+),0.5(+),0.7(+),0.8(+),0.9(+).
        let d = [0.5, 0.7, -0.2, 0.9, 0.3, -0.1, 0.4, 0.8];
        let report = wilcoxon_signed_rank(&d);
        assert_eq!(report.pairs, 8);
        assert_eq!(report.w_minus, 3.0, "ranks 1 + 2 of the negatives");
        assert_eq!(report.w_plus, 33.0, "36 total − 3");
        assert_eq!(report.statistic(), 3.0);
        assert_eq!(report.w_plus + report.w_minus, 8.0 * 9.0 / 2.0);
    }

    /// Ties share an average rank, and zeros are dropped.
    #[test]
    fn signed_rank_averages_ties_and_drops_zeros() {
        // |d| = [1,1,2,2] -> ranks 1.5,1.5,3.5,3.5. Signs +,-,+,+.
        let report = wilcoxon_signed_rank(&[1.0, -1.0, 2.0, 2.0]);
        assert_eq!(report.pairs, 4);
        assert_eq!(report.w_minus, 1.5);
        assert_eq!(report.w_plus, 1.5 + 3.5 + 3.5);

        // Zeros and non-finite are dropped.
        let z = wilcoxon_signed_rank(&[0.0, 1.0, -2.0, f64::NAN, f64::INFINITY]);
        assert_eq!(z.pairs, 2);
        assert_eq!(z.w_plus, 1.0);
        assert_eq!(z.w_minus, 2.0);

        // No differences at all -> no evidence, not a panic.
        let empty = wilcoxon_signed_rank(&[0.0, 0.0]);
        assert_eq!(empty.pairs, 0);
        assert_eq!(empty.one_sided_p(true), 1.0);
    }

    #[test]
    fn normal_cdf_is_calibrated() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-9);
        assert!((normal_cdf(1.6449) - 0.95).abs() < 1e-3);
        assert!((normal_cdf(-1.6449) - 0.05).abs() < 1e-3);
    }

    /// The paired decision: the same data yields opposite verdicts under the two
    /// directions, and a null sample never prunes.
    #[test]
    fn wilcoxon_worse_is_direction_aware() {
        // Candidate is larger than incumbent on 6 of 8 pairs (see the statistic
        // test): worse for minimize, better for maximize.
        let incumbent = [0.0; 8];
        let candidate = [0.5, 0.7, -0.2, 0.9, 0.3, -0.1, 0.4, 0.8];
        assert!(wilcoxon_worse(
            &candidate,
            &incumbent,
            Direction::Minimize,
            0.05,
            5
        ));
        assert!(!wilcoxon_worse(
            &candidate,
            &incumbent,
            Direction::Maximize,
            0.05,
            5
        ));

        // Identical samples: no difference, never worse.
        assert!(!wilcoxon_worse(
            &candidate,
            &candidate,
            Direction::Minimize,
            0.05,
            5
        ));
        // Too few pairs: not enough evidence.
        assert!(!wilcoxon_worse(
            &[1.0, 2.0],
            &[0.0, 0.0],
            Direction::Minimize,
            0.05,
            5
        ));
    }

    // ---- the WilcoxonPruner scheduler --------------------------------------

    fn completed(number: u64, curve: &[(u64, f64)]) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(500 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Complete;
        trial.values = curve.last().map(|&(_, v)| vec![v]);
        trial.intermediates = curve.iter().map(|&(s, v)| (s, vec![v])).collect();
        trial
    }

    struct StatefulSpy {
        calls: Mutex<Vec<&'static str>>,
    }

    impl StatefulSpy {
        fn new() -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
            }
        }

        fn record(&self, call: &'static str) {
            self.calls.lock().unwrap().push(call);
        }
    }

    impl Scheduler for StatefulSpy {
        fn scripted_capability(&self) -> ScriptedSchedulerCapability {
            self.record("scripted_capability");
            ScriptedSchedulerCapability::Nop
        }

        fn fan_report_mode(&self) -> FanReportMode {
            self.record("fan_report_mode");
            FanReportMode::AlignedAggregate
        }

        fn on_report(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _step: u64,
            _values: &[f64],
        ) -> crate::error::Result<Decision> {
            self.record("on_report");
            Ok(Decision::Pause)
        }

        fn on_trial_end(
            &self,
            _study: &StudyView,
            _trial: &FrozenTrial,
        ) -> crate::error::Result<Vec<Command>> {
            self.record("on_trial_end");
            Ok(vec![Command::ResumeTrial(TrialId::new(91))])
        }

        fn resume_candidates(&self, _study: &StudyView) -> crate::error::Result<Vec<Command>> {
            self.record("resume_candidates");
            Ok(vec![Command::ResumeTrial(TrialId::new(92))])
        }

        fn state(&self) -> crate::error::Result<Option<SchedulerState>> {
            self.record("state");
            Ok(Some(StateBlob::new(
                "stateful-spy",
                1,
                serde_json::json!({"restored": true}),
            )))
        }

        fn restore_state(&self, _blob: &SchedulerState) -> crate::error::Result<()> {
            self.record("restore_state");
            Ok(())
        }
    }

    #[test]
    fn wilcoxon_pruner_prunes_a_worse_trial_report_by_report() {
        // Incumbent completed with values 0.0 at steps 0..8 (minimize).
        let incumbent = completed(0, &(0..8).map(|s| (s, 0.0)).collect::<Vec<_>>());
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(incumbent);

        let pruner = WilcoxonPruner::new().with_min_pairs(5);
        let trial = meta(9);
        // Feed a candidate that is consistently worse (larger) than the incumbent.
        let candidate = [0.5, 0.7, 0.2, 0.9, 0.3, 0.1, 0.4, 0.8];
        let mut last = Decision::Continue;
        for (step, &v) in candidate.iter().enumerate() {
            last = pruner.on_report(&view, &trial, step as u64, &[v]).unwrap();
        }
        assert_eq!(
            last,
            Decision::Prune,
            "a consistently worse trial is pruned"
        );

        // A trial matching the incumbent is never pruned.
        let good = WilcoxonPruner::new().with_min_pairs(5);
        let good_trial = meta(10);
        for step in 0..8_u64 {
            assert_eq!(
                good.on_report(&view, &good_trial, step, &[0.0]).unwrap(),
                Decision::Continue
            );
        }
    }

    #[test]
    fn wilcoxon_pruner_needs_an_incumbent_and_is_inert_multi_objective() {
        let pruner = WilcoxonPruner::new().with_min_pairs(1);
        // No completed trial yet -> nothing to compare against.
        let empty = StudyView::new(STUDY, vec![Direction::Minimize], None);
        assert_eq!(
            pruner.on_report(&empty, &meta(0), 0, &[9.0]).unwrap(),
            Decision::Continue
        );
        // Multi-objective -> never prunes.
        let multi = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
        assert_eq!(
            pruner.on_report(&multi, &meta(0), 0, &[9.0, 9.0]).unwrap(),
            Decision::Continue
        );
        assert!(pruner.state().unwrap().is_none());
    }

    // ---- the Patient decorator ---------------------------------------------

    /// Patient delays an inner prune by exactly `patience` non-improving reports.
    #[test]
    fn patient_delays_an_inner_prune_by_n_reports() {
        // An inner scheduler that always prunes.
        #[derive(Debug)]
        struct AlwaysPrune;
        impl Scheduler for AlwaysPrune {
            fn on_report(
                &self,
                _: &StudyView,
                _: &TrialMeta,
                _: u64,
                _: &[f64],
            ) -> crate::error::Result<Decision> {
                Ok(Decision::Prune)
            }
        }

        let patient = Patient::new(3, Arc::new(AlwaysPrune));
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let trial = meta(0);

        // Report a non-improving (constant) curve. The first report improves over
        // the sentinel worst, so stale = 0; each identical report after is stale
        // += 1. The inner prune is honored only once stale >= 3.
        let values = [1.0, 1.0, 1.0, 1.0, 1.0];
        let decisions: Vec<Decision> = values
            .iter()
            .enumerate()
            .map(|(step, &v)| patient.on_report(&view, &trial, step as u64, &[v]).unwrap())
            .collect();
        // stale after each report: 0,1,2,3,4 -> prune honored at the 4th report.
        assert_eq!(
            decisions,
            [
                Decision::Continue,
                Decision::Continue,
                Decision::Continue,
                Decision::Prune,
                Decision::Prune
            ]
        );
    }

    #[test]
    fn patient_resets_on_improvement() {
        #[derive(Debug)]
        struct AlwaysPrune;
        impl Scheduler for AlwaysPrune {
            fn on_report(
                &self,
                _: &StudyView,
                _: &TrialMeta,
                _: u64,
                _: &[f64],
            ) -> crate::error::Result<Decision> {
                Ok(Decision::Prune)
            }
        }
        let patient = Patient::new(2, Arc::new(AlwaysPrune));
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let trial = meta(0);
        // Improve every other report (minimize: decreasing is improving).
        // values: 1.0(imp,stale0) 1.0(stale1) 0.5(imp,stale0) 0.5(stale1) 0.5(stale2->prune)
        let seq = [1.0, 1.0, 0.5, 0.5, 0.5];
        let out: Vec<Decision> = seq
            .iter()
            .enumerate()
            .map(|(s, &v)| patient.on_report(&view, &trial, s as u64, &[v]).unwrap())
            .collect();
        assert_eq!(
            out,
            [
                Decision::Continue,
                Decision::Continue,
                Decision::Continue,
                Decision::Continue,
                Decision::Prune
            ]
        );
    }

    #[test]
    fn patient_passes_through_when_inner_does_not_prune() {
        let patient = Patient::new(2, Arc::new(NopScheduler::new()));
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        assert_eq!(
            patient.on_report(&view, &meta(0), 0, &[5.0]).unwrap(),
            Decision::Continue
        );
        // Forwards on_trial_end + state to the inner.
        let frozen = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        assert_eq!(
            patient.on_trial_end(&view, &frozen).unwrap(),
            [] as [Command; 0]
        );
        assert!(patient.state().unwrap().is_none());
    }

    #[test]
    fn patient_forwards_every_scheduler_method() {
        let spy = Arc::new(StatefulSpy::new());
        let patient = Patient::new(0, spy.clone());
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let meta = meta(0);
        assert_eq!(
            patient.fan_report_mode(),
            FanReportMode::AlignedAggregate,
            "the decorator preserves the inner fan-report contract"
        );
        assert_eq!(
            Patient::new(0, Arc::new(super::super::pbt::Pbt::new(1).unwrap()))
                .population_report_mode(),
            super::super::PopulationReportMode::Batched,
            "the decorator preserves an inner population-report contract"
        );
        assert_eq!(
            patient.scripted_capability(),
            ScriptedSchedulerCapability::Unsupported,
            "a decorator is not reconstructible merely because its inner is Nop-like"
        );
        let decorated_nop = Patient::new(0, Arc::new(NopScheduler::new()));
        assert_eq!(
            decorated_nop.scripted_capability(),
            ScriptedSchedulerCapability::Unsupported,
            "wrapping the exact Nop scheduler must not make Patient scriptable"
        );
        assert_eq!(
            patient.on_report(&view, &meta, 1, &[0.5]).unwrap(),
            Decision::Pause
        );

        let frozen = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        assert_eq!(
            patient.on_trial_end(&view, &frozen).unwrap(),
            vec![Command::ResumeTrial(TrialId::new(91))]
        );
        assert_eq!(
            patient.resume_candidates(&view).unwrap(),
            vec![Command::ResumeTrial(TrialId::new(92))]
        );
        let blob = patient.state().unwrap().unwrap();
        patient.restore_state(&blob).unwrap();

        assert_eq!(
            *spy.calls.lock().unwrap(),
            [
                "fan_report_mode",
                "on_report",
                "on_trial_end",
                "resume_candidates",
                "state",
                "restore_state"
            ]
        );
    }

    #[test]
    fn patient_forwards_freeze_thaw_state_across_reload() {
        let view = StudyView::new(STUDY, vec![Direction::Maximize], None);
        let reporter = meta(9);
        let patient = Patient::new(0, Arc::new(FreezeThaw::new(1).unwrap()));
        for (step, value) in [(1, 0.30), (2, 0.45), (3, 0.52)] {
            patient.on_report(&view, &reporter, step, &[value]).unwrap();
        }
        let blob = patient.state().unwrap().expect("the curve store has state");

        let restored = Patient::new(0, Arc::new(FreezeThaw::new(1).unwrap()));
        restored.restore_state(&blob).unwrap();
        assert_eq!(restored.state().unwrap(), Some(blob));

        let mut view = StudyView::new(STUDY, vec![Direction::Maximize], None);
        view.upsert(paused(1, &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4])));
        assert_eq!(
            restored.resume_candidates(&view).unwrap(),
            vec![Command::ResumeTrial(TrialId::new(101))],
            "Patient preserves FreezeThaw's slot-driven resume after restore"
        );
    }

    #[test]
    fn patient_uses_the_selected_objective_direction() {
        #[derive(Debug)]
        struct AlwaysPrune;

        impl Scheduler for AlwaysPrune {
            fn on_report(
                &self,
                _: &StudyView,
                _: &TrialMeta,
                _: u64,
                _: &[f64],
            ) -> crate::error::Result<Decision> {
                Ok(Decision::Prune)
            }
        }

        let patient = Patient::new(1, Arc::new(AlwaysPrune)).with_objective(1);
        let view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
        let trial = meta(0);
        assert_eq!(
            patient.on_report(&view, &trial, 0, &[100.0, 1.0]).unwrap(),
            Decision::Continue
        );
        // Objective 0 improves, but selected objective 1 gets worse. Using
        // directions()[0] would incorrectly reset patience here.
        assert_eq!(
            patient.on_report(&view, &trial, 1, &[0.0, 0.0]).unwrap(),
            Decision::Prune
        );
    }

    #[test]
    fn patient_rejects_an_out_of_range_objective_selector() {
        let patient = Patient::new(1, Arc::new(NopScheduler::new())).with_objective(2);
        let view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
        assert!(matches!(
            patient.on_report(&view, &meta(0), 0, &[1.0, 2.0]),
            Err(crate::error::Error::OutOfRange { param, .. }) if param == "objective"
        ));
    }

    /// Patient composes over a real pruner: it suppresses an ASHA prune that
    /// would otherwise fire immediately at a rung.
    #[test]
    fn patient_composes_over_asha() {
        let asha = AshaPruner::new(1, 27, 3).unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        // Populate rung 1 with strong competitors so a weak candidate is pruned.
        for (n, value) in [1.0, 1.0, 1.0, 1.0, 1.0].into_iter().enumerate() {
            let mut t = completed(n as u64, &[(1, value)]);
            t.intermediates = vec![(1, vec![value])];
            view.upsert(t);
        }
        let trial = meta(9);
        // Bare ASHA prunes the weak candidate at rung 1 immediately.
        assert_eq!(
            asha.on_report(&view, &trial, 1, &[99.0]).unwrap(),
            Decision::Prune
        );
        // Wrapped in Patient(2), the same first report is suppressed.
        let patient = Patient::new(2, Arc::new(AshaPruner::new(1, 27, 3).unwrap()));
        assert_eq!(
            patient.on_report(&view, &trial, 1, &[99.0]).unwrap(),
            Decision::Continue
        );
    }
}
