use super::super::{Command, Decision, Scheduler, SchedulerState};
use super::pow3;
use crate::direction::Direction;
use crate::error;
use crate::error::Result;
use crate::id::TrialId;
use crate::scheduler::rung;
use crate::storage::StateBlob;
use crate::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState};
use crate::view::StudyView;
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};
#[cfg(test)]
use std::thread;

/// The default minimum number of curve points before a trial can be modelled.
///
/// The pow-3 fit has three free parameters, so four points is the smallest curve
/// that over-determines it; below this a trial always [continues](Decision::Continue).
pub const DEFAULT_MIN_POINTS: usize = 4;

/// The default reduction factor `η` for the extrapolated-asymptote promotion
/// rule: keep the top half of the field by predicted asymptote, freeze the rest.
///
/// Named distinctly from [`AshaPruner`](super::super::AshaPruner)'s
/// [`DEFAULT_REDUCTION_FACTOR`](super::super::DEFAULT_REDUCTION_FACTOR) because freeze-thaw
/// surveys aggressively (a factor of two decides with a single competitor), where
/// ASHA's default keeps the top third.
pub const DEFAULT_FREEZE_FACTOR: u32 = 2;

/// The default acquisition exploration coefficient `κ` in `ĉ + κ·σ̂`.
///
/// One residual standard deviation of optimism — the UCB member of the
/// MFPI/UCB family the resume rule is drawn from. Larger `κ` thaws more
/// uncertain trials; `0` thaws purely by predicted
/// asymptote.
pub const DEFAULT_KAPPA: f64 = 1.0;

/// The `kind` tag of the persisted curve-store [`StateBlob`].
pub const FREEZE_THAW_BLOB_KIND: &str = "atune.freeze_thaw";

/// The schema version of the [`FREEZE_THAW_BLOB_KIND`] payload.
pub const FREEZE_THAW_BLOB_VERSION: u32 = 1;

/// The accumulated partial curves `FreezeThaw` persists — the reason it is a
/// stateful scheduler.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct CurveStore {
    /// `trial id → [(step, value)]`, one entry per trial that has reported.
    ///
    /// Keyed by the raw trial id so it round-trips through JSON unchanged; kept
    /// sorted and de-duplicated by step.
    pub(super) curves: BTreeMap<u64, Vec<(u64, f64)>>,
}

impl CurveStore {
    /// Refuses curves that violate the ordering required by `record_point`'s
    /// binary search, or values that could not have been emitted by the state
    /// encoder.
    fn validate_restored_state(&self) -> Result<()> {
        for (&trial, curve) in &self.curves {
            if curve.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
                return Err(error::Error::Storage(format!(
                    "FreezeThaw state: trial {trial} curve steps are not strictly increasing"
                )));
            }
            if curve.iter().any(|(_, value)| !value.is_finite()) {
                return Err(error::Error::Storage(format!(
                    "FreezeThaw state: trial {trial} curve contains a non-finite value"
                )));
            }
        }
        Ok(())
    }
}

/// The freeze-thaw scheduler: pause many, extrapolate, resume the promising few.
///
/// See the module documentation for the model, the pause and resume rules, the
/// state contract and the determinism statement.
///
/// ```
/// use atune_core::scheduler::FreezeThaw;
///
/// // Decide every 1 resource unit, model from 4 points, keep the top half by
/// // extrapolated asymptote, thaw with one σ of optimism.
/// let ft = FreezeThaw::try_new(1)?;
/// assert_eq!(ft.interval(), 1);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug)]
pub struct FreezeThaw {
    /// The cadence, in the study's [`ResourceUnit`](crate::study::ResourceUnit),
    /// at which a pause may be decided.
    interval: u64,
    /// The minimum number of curve points before a trial is modelled.
    min_points: usize,
    /// The reduction factor `η` of the extrapolated-asymptote promotion rule.
    reduction_factor: u32,
    /// The acquisition exploration coefficient `κ`.
    kappa: f64,
    /// Which objective dimension to model (single-objective only).
    obj: usize,
    /// The accumulated partial curves, behind interior mutability so `&self`
    /// suffices (the study holds `Arc<dyn Scheduler>`).
    store: Mutex<CurveStore>,
    /// Fitted competitor asymptotes, keyed by trial id together with the exact
    /// curve they were fitted from. An in-memory optimization only: it
    /// never enters the persisted blob, and a changed curve refits.
    fit_cache: Mutex<FitCache>,
}

/// A competitor curve and the asymptote fitted from it.
type FitEntry = (Vec<(u64, f64)>, Option<(f64, f64)>);

/// `trial id → (curve, fit)`: the last competitor curve fitted and its result.
type FitCache = BTreeMap<u64, FitEntry>;

#[cfg(test)]
std::thread_local! {
    /// This thread's competitor-fit lookups as `(reused, refitted)`.
    static COMPETITOR_FITS: Cell<(usize, usize)> =
        const { Cell::new((0, 0)) };
}

/// This thread's competitor-fit lookups since the last call, as
/// `(reused, refitted)`.
#[cfg(test)]
pub(super) fn take_competitor_fits() -> (usize, usize) {
    COMPETITOR_FITS.replace((0, 0))
}

impl FreezeThaw {
    /// Builds a freeze-thaw scheduler that decides every `interval` resource
    /// units, with [`DEFAULT_MIN_POINTS`], [`DEFAULT_FREEZE_FACTOR`] and
    /// [`DEFAULT_KAPPA`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `interval`
    /// is `0` — an interval of zero would try to decide before a trial has run,
    /// exactly as a [`Pbt`](super::super::Pbt) interval of zero does.
    pub fn try_new(interval: u64) -> Result<Self> {
        if interval == 0 {
            return Err(error::Error::InvalidSpace(
                "a FreezeThaw interval must be >= 1: an interval of 0 would decide before a trial \
                 has trained"
                    .into(),
            ));
        }
        Ok(Self {
            interval,
            min_points: DEFAULT_MIN_POINTS,
            reduction_factor: DEFAULT_FREEZE_FACTOR,
            kappa: DEFAULT_KAPPA,
            obj: 0,
            store: Mutex::new(CurveStore::default()),
            fit_cache: Mutex::new(BTreeMap::new()),
        })
    }

    /// Sets the minimum number of curve points before a trial is modelled
    /// (clamped to at least three — the pow-3 fit needs three parameters).
    #[must_use]
    pub fn with_min_points(mut self, min_points: usize) -> Self {
        self.min_points = min_points.max(3);
        self
    }

    /// Sets the reduction factor `η` of the extrapolated-asymptote promotion rule
    /// (clamped to at least [`MIN_REDUCTION_FACTOR`](super::super::MIN_REDUCTION_FACTOR)).
    #[must_use]
    pub fn with_reduction_factor(mut self, reduction_factor: u32) -> Self {
        self.reduction_factor = reduction_factor.max(super::super::MIN_REDUCTION_FACTOR);
        self
    }

    /// Sets the acquisition exploration coefficient `κ` (clamped to be
    /// non-negative).
    #[must_use]
    pub fn with_kappa(mut self, kappa: f64) -> Self {
        self.kappa = if kappa.is_finite() {
            kappa.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Selects which objective dimension `FreezeThaw` models (default `0`).
    #[must_use]
    pub const fn with_objective(mut self, obj: usize) -> Self {
        self.obj = obj;
        self
    }

    /// The cadence at which a pause may be decided.
    #[must_use]
    pub const fn interval(&self) -> u64 {
        self.interval
    }

    /// The minimum number of curve points before a trial is modelled.
    #[must_use]
    pub const fn min_points(&self) -> usize {
        self.min_points
    }

    /// The reduction factor `η` of the extrapolated-asymptote promotion rule.
    #[must_use]
    pub const fn reduction_factor(&self) -> u32 {
        self.reduction_factor
    }

    /// The acquisition exploration coefficient `κ`.
    #[must_use]
    pub const fn kappa(&self) -> f64 {
        self.kappa
    }

    /// Locks the curve store.
    pub(super) fn lock(&self) -> Result<MutexGuard<'_, CurveStore>> {
        self.store
            .lock()
            .map_err(|_| error::Error::Scheduler("FreezeThaw curve store mutex is poisoned".into()))
    }

    /// Locks the competitor fit cache.
    fn lock_fit_cache(&self) -> Result<MutexGuard<'_, FitCache>> {
        self.fit_cache
            .lock()
            .map_err(|_| error::Error::Scheduler("FreezeThaw fit cache mutex is poisoned".into()))
    }

    /// The cached fit for competitor `trial`, if one is cached.
    #[cfg(test)]
    pub(super) fn cached_fit(&self, trial: TrialId) -> Option<FitEntry> {
        self.fit_cache.lock().ok()?.get(&trial.get()).cloned()
    }

    #[cfg(test)]
    pub(super) fn poison_store_for_test(&self) {
        thread::scope(|scope| {
            let handle = scope.spawn(|| {
                let _guard = self.store.lock().unwrap();
                panic!("poison FreezeThaw curve store for regression coverage");
            });
            assert!(handle.join().is_err(), "the scoped worker must panic");
        });
    }

    /// Records `(step, value)` on `trial`'s accumulated curve, replacing any
    /// point already at that step and keeping the curve sorted by step.
    pub(super) fn record_point(&self, trial: TrialId, step: u64, value: f64) -> Result<()> {
        let mut store = self.lock()?;
        let curve = store.curves.entry(trial.get()).or_default();
        match curve.binary_search_by_key(&step, |&(s, _)| s) {
            Ok(index) => curve[index].1 = value,
            Err(index) => curve.insert(index, (step, value)),
        }
        Ok(())
    }

    /// A copy of `trial`'s accumulated curve, or empty if it has reported none.
    pub(super) fn curve_of(&self, trial: TrialId) -> Result<Vec<(u64, f64)>> {
        Ok(self
            .lock()?
            .curves
            .get(&trial.get())
            .cloned()
            .unwrap_or_default())
    }

    /// The full `(step, value)` curve to model the **reporting** trial from,
    /// merging what the store still holds with what the ask-time view already
    /// carries for it.
    ///
    /// The store is the source of truth for a *fresh* reporter (it is absent from
    /// the ask-time [`StudyView`], created after that sync — the module doc's
    /// stateful-scheduler premise), so for one the merge is exactly the store
    /// curve. A *resumed* reporter, by contrast, **is** in the view — as the
    /// paused trial it was — with its pre-pause points persisted there; the store
    /// carries only the tail reported since the resume. Merging the two (the store
    /// wins any shared step) reconstructs the whole curve either way, which is what
    /// lets [`prune_settled`](Self::prune_settled) evict a paused trial's now
    /// redundant store copy without starving its decision after a thaw. Byte
    /// identical to reading the store alone whenever the store still holds every
    /// point, which is the only case the pre-eviction code could produce.
    pub(super) fn reporter_curve(
        &self,
        view: &StudyView,
        reporter: TrialId,
    ) -> Result<Vec<(u64, f64)>> {
        let mut merged: BTreeMap<u64, f64> = BTreeMap::new();
        if let Some(trial) = view.all().find(|trial| trial.id == reporter) {
            for (step, value) in curve_from_intermediates(trial, self.obj) {
                merged.insert(step, value);
            }
        }
        for (step, value) in self.curve_of(reporter)? {
            merged.insert(step, value);
        }
        Ok(merged.into_iter().collect())
    }

    /// Evicts from the store every curve the ask-time view now carries itself —
    /// the bound that keeps a paused-but-never-thawed trial from leaking its
    /// points for the life of the study (FIX C).
    ///
    /// A trial that has left the running/waiting set — paused, completed, pruned
    /// or failed — appears in the view with its curve (`occupies_population` /
    /// [`curve_from_intermediates`]), so the store copy is dead weight: the resume
    /// acquisition reads paused trials straight from the view, and a resumed trial
    /// rebuilds its curve through [`reporter_curve`](Self::reporter_curve). Only
    /// actively-running trials, whose freshly reported points are not yet in any
    /// view, must stay. Called on every report and every trial end, so the store
    /// never holds more than roughly the concurrently-running trials plus the
    /// `keep` reporter — bounded by parallelism, not by the study's length.
    ///
    /// A settled snapshot can be stale: another worker may have resumed the
    /// trial and already reported a new tail, which this view does not carry.
    /// A store curve is therefore evicted only when every point it holds
    /// is represented in this same view.
    pub(super) fn prune_settled(&self, view: &StudyView, keep: TrialId) -> Result<()> {
        let mut store = self.lock()?;
        if store.curves.is_empty() {
            return Ok(());
        }
        for trial in view.all() {
            if trial.id != keep && !matches!(trial.state, TrialState::Running | TrialState::Waiting)
            {
                let Some(stored) = store.curves.get(&trial.id.get()) else {
                    continue;
                };
                let view_curve = curve_from_intermediates(trial, self.obj);
                if stored.iter().all(|point| view_curve.contains(point)) {
                    store.curves.remove(&trial.id.get());
                }
            }
        }
        Ok(())
    }

    /// The competitor `trial`'s rising-frame asymptote, reusing the cached fit
    /// while its view curve is unchanged.
    ///
    /// The fit is a pure function of the curve, so a hit returns exactly what
    /// a refit would.
    fn cached_asymptote(
        &self,
        trial: &FrozenTrial,
        direction: Direction,
    ) -> Result<Option<(f64, f64)>> {
        let curve = curve_from_intermediates(trial, self.obj);
        let mut cache = self.lock_fit_cache()?;
        if let Some((cached_curve, fit)) = cache.get(&trial.id.get())
            && *cached_curve == curve
        {
            #[cfg(test)]
            COMPETITOR_FITS.set((COMPETITOR_FITS.get().0 + 1, COMPETITOR_FITS.get().1));
            return Ok(*fit);
        }
        #[cfg(test)]
        COMPETITOR_FITS.set((COMPETITOR_FITS.get().0, COMPETITOR_FITS.get().1 + 1));
        let fit = self.rising_asymptote(&curve, direction);
        cache.insert(trial.id.get(), (curve, fit));
        Ok(fit)
    }

    /// The rising-frame extrapolated asymptote `ĉ` and its uncertainty `σ̂` for a
    /// curve, or `None` when it has too few points or cannot be fitted.
    ///
    /// The values are transformed into the rising frame (negated for a
    /// [`Minimize`](Direction::Minimize) study), so a larger `ĉ` is always more
    /// promising — see the [`FreezeThaw`] module documentation.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "resource steps are small integers, far inside f64's exact-integer range"
    )]
    fn rising_asymptote(&self, curve: &[(u64, f64)], direction: Direction) -> Option<(f64, f64)> {
        let sign = rising_sign(direction);
        let points: Vec<(f64, f64)> = curve
            .iter()
            .filter(|&&(step, value)| step >= 1 && value.is_finite())
            .map(|&(step, value)| (step as f64, sign * value))
            .collect();
        if points.len() < self.min_points {
            return None;
        }
        pow3::fit_pow3(&points).map(|fit| (fit.c, fit.sigma))
    }

    /// The pause decision for the trial `reporter` at `step`, computed from the
    /// accumulated curves and the ask-time view. Split out of
    /// [`on_report`](Scheduler::on_report) so it is testable without the loop.
    fn decide_pause(&self, view: &StudyView, reporter: TrialId, step: u64) -> Result<Decision> {
        let [direction] = view.directions() else {
            // Single objective only: a multi-objective study is never paused
            // rather than gate on one dimension (ASHA's rule).
            return Ok(Decision::Continue);
        };
        let direction = *direction;

        // Only an exact interval boundary is a decision point (step 0 is the
        // start line, never a boundary), so the modelled curve is the value *at*
        // that resource — the same discipline ASHA and PBT follow.
        if step == 0 || !step.is_multiple_of(self.interval) {
            return Ok(Decision::Continue);
        }

        let curve = self.reporter_curve(view, reporter)?;
        let Some((reporter_asymptote, _)) = self.rising_asymptote(&curve, direction) else {
            // Too few points or an unfittable curve: never freeze on no model.
            return Ok(Decision::Continue);
        };

        // The competitors' extrapolated asymptotes, read from the view (the
        // reporter is not in it). The reporter is added in explicitly, exactly as
        // ASHA adds its own value to the rung's occupants.
        let mut asymptotes: Vec<f64> = Vec::new();
        let competing_trials = view
            .all()
            .filter(|trial| trial.id != reporter && rung::occupies_population(trial.state));
        for trial in competing_trials {
            if let Some((asymptote, _)) = self.cached_asymptote(trial, direction)? {
                asymptotes.push(asymptote);
            }
        }
        asymptotes.push(reporter_asymptote);

        // Rising-frame asymptotes are always "larger is better", so the promotion
        // rule is evaluated as a maximization whatever the study's direction.
        if rung::is_promotable(
            &asymptotes,
            reporter_asymptote,
            Direction::Maximize,
            self.reduction_factor,
        ) {
            Ok(Decision::Continue)
        } else {
            Ok(Decision::Pause)
        }
    }

    /// The resume decision at a trial's end: the best paused trial to thaw, if any
    /// is worth a work slot. Split out of
    /// [`on_trial_end`](Scheduler::on_trial_end) so it is testable without the loop.
    fn decide_resume(&self, view: &StudyView) -> Vec<Command> {
        let [direction] = view.directions() else {
            return Vec::new();
        };
        let direction = *direction;

        // Rank the paused trials by the MFPI/UCB acquisition ĉ + κ·σ̂, breaking
        // ties by the lower trial id so the choice never depends on iteration
        // quirks.
        let mut best: Option<(f64, TrialId)> = None;
        let paused_trials = view.all().filter(|trial| trial.state == TrialState::Paused);
        for trial in paused_trials {
            let curve = curve_from_intermediates(trial, self.obj);
            if let Some((asymptote, sigma)) = self.rising_asymptote(&curve, direction) {
                let score = asymptote + self.kappa * sigma;
                // Strictly higher acquisition wins; an exact tie (identical
                // inputs give identical fits) breaks to the lower trial id, so
                // the choice never depends on iteration order. `<`/`>` avoid
                // the float-equality lint the tie would otherwise trip.
                let take = best.is_none_or(|(best_score, best_id)| {
                    if score > best_score {
                        true
                    } else if score < best_score {
                        false
                    } else {
                        trial.id < best_id
                    }
                });
                if take {
                    best = Some((score, trial.id));
                }
            }
        }
        let Some((score, target)) = best else {
            return Vec::new();
        };

        // Only thaw if the paused trial's most optimistic asymptote could still
        // beat the incumbent completed trial: freeze-thaw does not spend a slot on
        // a trial already behind on its best case. With no incumbent yet, thaw the
        // best candidate to start building a field.
        match incumbent_rising_value(view, direction) {
            Some(bar) if score <= bar => Vec::new(),
            _ => vec![Command::ResumeTrial(target)],
        }
    }
}

/// The best *completed* trial's value in the rising frame — the bar the resume
/// acquisition must clear to be worth a slot.
fn incumbent_rising_value(view: &StudyView, direction: Direction) -> Option<f64> {
    let sign = rising_sign(direction);
    view.completed()
        .filter_map(FrozenTrial::single_objective_value)
        .filter(|value| value.is_finite())
        .map(|value| sign * value)
        .reduce(f64::max)
}

/// Maps an objective into the frame where larger values are always better.
const fn rising_sign(direction: Direction) -> f64 {
    match direction {
        Direction::Maximize => 1.0,
        Direction::Minimize => -1.0,
    }
}

impl Scheduler for FreezeThaw {
    fn fan_report_mode(&self) -> super::super::FanReportMode {
        super::super::FanReportMode::AlignedAggregate
    }

    /// Accumulates the reported point and pauses a trial whose extrapolated
    /// asymptote is not in the promotable set; see the [type docs](FreezeThaw).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if the selected
    /// objective is not present in the study. [`Error::Scheduler`](crate::error::Error::Scheduler)
    /// if the curve store or fit cache mutex is poisoned.
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        if self.obj >= study.directions().len() {
            return Err(error::Error::InvalidSpace(format!(
                "FreezeThaw objective index {} is outside the study's {} objective(s)",
                self.obj,
                study.directions().len()
            )));
        }
        let Some(&value) = values.get(self.obj) else {
            return Ok(Decision::Continue);
        };
        // A non-finite report is not a curve point (it cannot survive the JSON
        // state blob and cannot be fitted), so it is not accumulated; the trial's
        // existing curve still decides.
        if value.is_finite() {
            self.record_point(trial.id, step, value)?;
        }
        let decision = self.decide_pause(study, trial.id, step)?;
        // Bound the store: any trial the view now carries itself is redundant here
        // (FIX C). The reporter is exempt — its just-recorded point is not yet in
        // any view.
        self.prune_settled(study, trial.id)?;
        Ok(decision)
    }

    /// Evicts the finished trial's accumulated curve and thaws the best paused
    /// trial, if one is worth a freed slot; see the [type docs](FreezeThaw).
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`](crate::error::Error::Scheduler) if the curve store
    /// mutex is poisoned.
    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        // A finished trial's curve is available from the view now, so the store
        // no longer needs it — evict to bound growth. Sweep every other settled
        // trial too (FIX C), so a paused-but-never-thawed trial cannot accumulate
        // its curve for the life of the study.
        self.lock()?.curves.remove(&trial.id.get());
        self.prune_settled(study, trial.id)?;
        Ok(self.decide_resume(study))
    }

    /// The best paused trial to thaw on a **freed work slot** — the slot-driven
    /// resume the study loop consults in [`ask`](crate::study::Study::ask) before
    /// starting fresh work.
    ///
    /// Freeze-thaw pauses trials whose thaw no *terminal completion* may ever
    /// trigger ([`on_trial_end`](Scheduler::on_trial_end) fires only on a finish,
    /// and a slot here was freed by a **pause**), so without this a genuinely
    /// promising frozen trial is stranded and the budget is burned on fresh trials
    /// that also freeze (FIX B). The decision is the identical `decide_resume` the
    /// terminal [`on_trial_end`](Scheduler::on_trial_end) path uses — the best
    /// acquisition `ĉ + κ·σ̂` among the paused trials, resumed only if it can still
    /// beat the incumbent — so the two paths never disagree.
    ///
    /// # Errors
    ///
    /// Never — the decision is total.
    fn resume_candidates(&self, study: &StudyView) -> Result<Vec<Command>> {
        Ok(self.decide_resume(study))
    }

    /// The accumulated curve store, serialized. `FreezeThaw` is stateful (the
    /// reporting trial's own curve is not in the [`StudyView`]
    /// [`on_report`](Scheduler::on_report) is handed), so this is `Some` whenever
    /// any trial has reported.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`](crate::error::Error::Storage) if the store cannot be
    /// serialized. [`Error::Scheduler`](crate::error::Error::Scheduler) if the
    /// curve store mutex is poisoned.
    fn state(&self) -> Result<Option<SchedulerState>> {
        let store = self.lock()?;
        if store.curves.is_empty() {
            return Ok(None);
        }
        let blob = StateBlob::encode(FREEZE_THAW_BLOB_KIND, FREEZE_THAW_BLOB_VERSION, &*store)?;
        Ok(Some(blob))
    }

    /// Restores the accumulated curve store from a persisted blob, so a resumed
    /// study continues with the exact partial curves the previous handle had.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`](crate::error::Error::Storage) if the blob cannot be
    /// decoded or its curves are not strictly increasing by step.
    /// [`Error::Incompatible`](crate::error::Error::Incompatible) if
    /// the blob has another kind or schema version. [`Error::Scheduler`](crate::error::Error::Scheduler)
    /// if the curve store mutex is poisoned.
    fn restore_state(&self, blob: &SchedulerState) -> Result<()> {
        blob.ensure_schema(
            FREEZE_THAW_BLOB_KIND,
            FREEZE_THAW_BLOB_VERSION,
            "scheduler state",
        )?;
        let restored: CurveStore = blob.decode()?;
        restored.validate_restored_state()?;
        *self.lock()? = restored;
        self.lock_fit_cache()?.clear();
        Ok(())
    }
}

/// A trial's single-objective intermediate curve as `(step, value)` points.
fn curve_from_intermediates(trial: &FrozenTrial, obj: usize) -> Vec<(u64, f64)> {
    trial
        .intermediates
        .iter()
        .filter_map(|Intermediate { step, values }| values.get(obj).map(|&value| (*step, value)))
        .collect()
}
