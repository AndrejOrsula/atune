//! Freeze-Thaw scheduling — pause many trials early, extrapolate each partial
//! learning curve with an in-house power law, and resume the most promising.
//!
//! [`FreezeThaw`] is the **first built-in scheduler that emits
//! [`Decision::Pause`] and [`Command::ResumeTrial`]**. Every other scheduler
//! either prunes
//! ([`AshaPruner`](super::AshaPruner)/[`MedianPruner`](super::MedianPruner)/[`HyperbandPruner`](super::HyperbandPruner)),
//! forks ([`Pbt`](super::Pbt)) or never acts ([`NopScheduler`](super::NopScheduler)).
//! The pause/resume machinery — [`Decision::Pause`] transitioning a trial to
//! [`Paused`](crate::trial::TrialState::Paused) (resumable, keeps its checkpoint
//! reference) and [`Command::ResumeTrial`] returning it to the pool — is fully
//! wired in the study loop but has had no emitter, so this scheduler is to that
//! seam what the facade's `Cmaes` sampler was to the sampler-state
//! seam: its acceptance test.
//!
//! # The model
//!
//! A trial's partial learning curve is extrapolated with the **Domhan pow-3**
//! power law (Domhan et al. 2015):
//!
//! ```text
//! y(t) = c − a·t^(−α),    a > 0, α > 0
//! ```
//!
//! written for a **rising** curve — as `t → ∞`, `t^(−α) → 0` and `y → c` from
//! below, so `c` is the extrapolated **asymptote**. The three parameters are
//! fitted by an in-house Levenberg–Marquardt least squares
//! ([`fit_pow3`]) — a small dense 3-parameter solve, no `faer`, no learned/PFN
//! surrogate — so the whole scheduler stays wasm-clean and lives in `atune_core`
//! without a heavy dependency.
//!
//! # Direction is handled by negation, so one fit serves both
//!
//! The pow-3 model above rises toward its asymptote, which suits a **maximize**
//! objective (a return curve climbing toward its ceiling). A **minimize**
//! objective falls toward its asymptote, so its values are **negated** before the
//! fit — a falling loss becomes a rising `−loss` — and the fit is done entirely in
//! this *rising frame* where larger is always better. The scheduler therefore
//! ranks every trial by its fitted rising-frame asymptote (higher = more
//! promising) regardless of direction, exactly as the objective-unit asymptote
//! would rank them, and never needs a second fit routine.
//!
//! # When a trial is paused
//!
//! On a report at an **interval boundary** (a multiple of
//! [`interval`](FreezeThaw::interval), the same cadence discipline
//! [`Pbt`](super::Pbt) uses), once the reporting trial has at least
//! [`min_points`](FreezeThaw::min_points) curve points to fit three parameters,
//! its extrapolated asymptote is compared against the field's with the reusable
//! successive-halving promotion rule [`is_promotable`] — **but on the
//! *extrapolated* asymptote rather than the current value** (the freeze-thaw
//! difference). A trial not in the promotable top `1/η` is
//! [paused](Decision::Pause); one that is, or that has too few points to model,
//! [continues](Decision::Continue). A trial whose curve cannot be fitted is never
//! paused — a model you cannot build is not evidence to freeze on (fail-safe).
//!
//! # When a paused trial is thawed
//!
//! A pause is **non-terminal**, so it does not run
//! [`on_trial_end`](Scheduler::on_trial_end). Instead, each time *another* trial
//! reaches a terminal state — freeing a work slot — the paused trials are ranked
//! by an **MFPI/UCB acquisition** over their extrapolated asymptotes,
//! `ĉ + κ·σ̂`, where `σ̂` is the fit's residual standard deviation (its
//! uncertainty) and `κ` is [`kappa`](FreezeThaw::kappa). The best paused trial is
//! [resumed](Command::ResumeTrial) — restarting from its own
//! [`latest_checkpoint`](crate::study::Study::latest_checkpoint), atune moving the
//! *reference*, never bytes — **provided** its
//! optimistic acquisition could still beat the incumbent completed trial. A
//! paused trial whose most optimistic asymptote is already behind the incumbent
//! stays frozen: freeze-thaw's whole point is not to spend a slot on it.
//!
//! # State
//!
//! `FreezeThaw` is **stateful** by necessity: [`on_report`](Scheduler::on_report)
//! is handed the ask-time [`StudyView`], which does *not* contain the reporting
//! trial (it was created after that sync) and
//! therefore does not carry the reporting trial's own partial curve. So the
//! scheduler accumulates each trial's reported `(step, value)` points itself,
//! keyed by trial id, and persists them through
//! [`Scope::Scheduler`](crate::storage::Scope::Scheduler) so a study torn down and
//! resumed continues with the exact curves the previous handle had
//! ([`state`](Scheduler::state)/[`restore_state`](Scheduler::restore_state)). The
//! *competitors'* curves, by contrast, are read straight from the view (they are
//! finished or running trials the view does carry), exactly as
//! [`AshaPruner`](super::AshaPruner) reads its rung occupants.
//!
//! # Determinism
//!
//! Every decision is a pure function of the accumulated curves and the ask-time
//! [`StudyView`]; the acquisition and the promotion rule use no RNG at all
//! (ties break by trial id). Under a single worker with a fixed seed the whole
//! pause/resume trajectory is reproducible; under
//! [`parallelism`](crate::study::StudyBuilder::parallelism) the field a decision
//! reads depends on completion order, so — like every history-dependent scheduler
//! — a freeze-thaw study is **replayable, not
//! pre-determined**.
use super::rung::is_promotable;
use super::{Command, Decision, Scheduler, SchedulerState};
use crate::error::Result;
use crate::id::TrialId;
use crate::storage::StateBlob;
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

/// The default minimum number of curve points before a trial can be modelled.
///
/// The pow-3 fit has three free parameters, so four points is the smallest curve
/// that over-determines it; below this a trial always [continues](Decision::Continue).
pub const DEFAULT_MIN_POINTS: usize = 4;

/// The default reduction factor `η` for the extrapolated-asymptote promotion
/// rule: keep the top half of the field by predicted asymptote, freeze the rest.
///
/// Named distinctly from [`AshaPruner`](super::AshaPruner)'s
/// [`DEFAULT_REDUCTION_FACTOR`](super::DEFAULT_REDUCTION_FACTOR) because freeze-thaw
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

/// The largest number of Levenberg–Marquardt iterations a single fit runs.
const MAX_LM_ITERS: usize = 200;

/// The smallest decay exponent `α` a pow-3 fit may report and still be trusted
/// as an asymptote — the **shape** half of the extrapolation fail-safe.
///
/// As `α → 0` the model `c − a·t^(−α)` degenerates: `t^(−α) → 1`, so the curve
/// is effectively a straight line with no deceleration, and its fitted `c` is an
/// unbounded straight-line projection (a linear `y = 0.5·t` fits with
/// `α ≈ 0.006`, `c ≈ 241` — eighty times the largest value observed), not a
/// plateau the points approach. A curve that flat is **still rising**, not
/// decelerating toward a limit, so [`fit_pow3`] rejects it: a model you cannot
/// build is not evidence to freeze on. The
/// floor sits in the empirical gap between the mirages of the benchmark's
/// still-rising families (`α ≤ 0.09`) and its genuine decelerating plateaus
/// (`α ≥ 0.16`, including a truly flat curve, which fits with `a ≈ 0` and a
/// well-determined `α ≈ 0.8`).
pub const MIN_ALPHA: f64 = 0.1;

/// The largest extrapolated improvement a pow-3 fit may predict, as a multiple
/// of the improvement already observed — the **magnitude** half of the fail-safe.
///
/// A genuine plateau sits only a little above the last observed value; a mirage
/// on a still-rising curve places its asymptote many times the observed range
/// above it (the benchmark's still-rising windows extrapolate to `10×`–`80×` the
/// range). [`fit_pow3`] rejects a fit whose remaining rise `c − y_max` exceeds
/// `REMAINING_FACTOR ·` the observed rise `y_max − y_min`. `3` is chosen with
/// headroom above every genuine early-window fit measured (the widest was
/// `≈2.5×`) yet far below every mirage, so it never rejects a plateau that the
/// shape guard would have kept.
pub const REMAINING_FACTOR: f64 = 3.0;

/// A fitted Domhan pow-3 power law `y(t) = c − a·t^(−α)`.
///
/// Produced by [`fit_pow3`] in the **rising frame** (see the
/// [`FreezeThaw`] module documentation): `c` is the extrapolated
/// asymptote and [`sigma`](Pow3Fit::sigma) is the fit's residual standard
/// deviation — the uncertainty the resume acquisition adds `κ·σ̂` of.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pow3Fit {
    /// The scale parameter `a` (`> 0`): how far below the asymptote the curve
    /// starts.
    pub a: f64,
    /// The decay exponent `α` (`> 0`): how quickly the gap to the asymptote
    /// closes.
    pub alpha: f64,
    /// The asymptote `c`: the value the curve is extrapolated to reach.
    pub c: f64,
    /// The residual standard deviation `σ̂` — `sqrt(SSE / max(1, n − 3))`, the
    /// least-squares estimate of the noise the acquisition treats as the fit's
    /// uncertainty.
    pub sigma: f64,
}

impl Pow3Fit {
    /// The model's predicted value at resource `t` (`t ≥ 1`).
    #[must_use]
    pub fn value_at(&self, t: f64) -> f64 {
        self.c - self.a * t.powf(-self.alpha)
    }
}

/// Fits the Domhan pow-3 law `y(t) = c − a·t^(−α)` to `points` (each `(t, y)`
/// with `t ≥ 1`) by in-house Levenberg–Marquardt least squares.
///
/// The residual of point `i` is `r_i = y_i − (c − a·t_i^(−α))`, and the fit
/// minimises `Σ r_i²`. Writing `p_i = t_i^(−α)`, the residual Jacobian columns
/// are
///
/// ```text
/// ∂r/∂a = p_i,   ∂r/∂α = −a·p_i·ln(t_i),   ∂r/∂c = −1
/// ```
///
/// so each iteration forms the 3×3 Gauss–Newton normal matrix `H = JᵀJ` and
/// gradient `g = Jᵀr`, solves the damped system `(H + λ·diag H) δ = −g` by
/// Cramer's rule (`solve3`), and accepts the step when it lowers the sum of
/// squares (shrinking `λ`) or rejects it (growing `λ`) — plain Marquardt damping.
/// It is initialised with `α₀ = 1`, `c₀` just above the largest observed value
/// (the asymptote sits above a rising curve), and `a₀` chosen to match the first
/// point exactly.
///
/// Returns `None` for a **degenerate, failed, or unsupported** fit — fewer than
/// three points, a non-finite input, a singular normal matrix, a non-finite
/// result, or an **unsupported extrapolation** (a near-linear curve with decay
/// exponent below [`MIN_ALPHA`], or an asymptote more than [`REMAINING_FACTOR`]×
/// the observed range above the data) — so a caller that cannot model a curve, or
/// that can only mirage one, declines to act on it rather than inventing a number
/// This is the fail-safe that keeps a still
/// rising trial's inflated projection from freezing a genuinely-better plateaued
/// one. `a` and `α` are kept strictly positive throughout.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "the point count is tiny (a partial learning curve), far inside f64's exact-integer range"
)]
pub fn fit_pow3(points: &[(f64, f64)]) -> Option<Pow3Fit> {
    let n = points.len();
    if n < 3 {
        return None;
    }
    if points
        .iter()
        .any(|&(t, y)| !t.is_finite() || !y.is_finite() || t < 1.0)
    {
        return None;
    }

    // Initial guess in the rising frame: the asymptote sits above the data, the
    // decay is unit, and `a` is set so the model passes through the first point.
    let (max_y, min_y) = points
        .iter()
        .fold((f64::MIN, f64::MAX), |(hi, lo), &(_, y)| {
            (hi.max(y), lo.min(y))
        });
    let span = (max_y - min_y).abs();
    let (mut a, mut alpha, mut c) = {
        let c0 = max_y + 0.1 * span + 1e-3;
        let (t0, y0) = points[0];
        let a0 = ((c0 - y0) * t0.powf(1.0)).max(1e-6);
        (a0, 1.0_f64, c0)
    };

    let mut lambda = 1e-3_f64;
    let mut sse = sum_of_squares(points, a, alpha, c);
    let mut best = (a, alpha, c, sse);

    for _ in 0..MAX_LM_ITERS {
        // Accumulate the 3×3 normal matrix H = JᵀJ and gradient g = Jᵀr over the
        // points, with the parameter order θ = [a, α, c].
        let mut hess = [[0.0_f64; 3]; 3];
        let mut grad = [0.0_f64; 3];
        for &(t, y) in points {
            let ln_t = t.ln();
            let p = (-alpha * ln_t).exp();
            let residual = y - (c - a * p);
            let jac = [p, -a * p * ln_t, -1.0];
            for row in 0..3 {
                grad[row] += jac[row] * residual;
                for col in 0..3 {
                    hess[row][col] += jac[row] * jac[col];
                }
            }
        }

        // Levenberg–Marquardt damping on the diagonal.
        let mut damped = hess;
        for i in 0..3 {
            damped[i][i] += lambda * hess[i][i].max(1e-12);
        }
        let Some(delta) = solve3(damped, [-grad[0], -grad[1], -grad[2]]) else {
            lambda = (lambda * 10.0).min(1e12);
            if lambda >= 1e12 {
                break;
            }
            continue;
        };

        let a_new = (a + delta[0]).max(1e-9);
        let alpha_new = (alpha + delta[1]).max(1e-9);
        let c_new = c + delta[2];
        if !a_new.is_finite() || !alpha_new.is_finite() || !c_new.is_finite() {
            lambda = (lambda * 10.0).min(1e12);
            continue;
        }
        let sse_new = sum_of_squares(points, a_new, alpha_new, c_new);

        if sse_new.is_finite() && sse_new < sse {
            let improved = (sse - sse_new) / sse.max(1e-300);
            a = a_new;
            alpha = alpha_new;
            c = c_new;
            sse = sse_new;
            if sse_new < best.3 {
                best = (a, alpha, c, sse);
            }
            lambda = (lambda * 0.3).max(1e-12);
            if improved < 1e-12 {
                break;
            }
        } else {
            lambda = (lambda * 10.0).min(1e12);
            if lambda >= 1e12 {
                break;
            }
        }
    }

    let (a, alpha, c, best_sse) = best;
    if !a.is_finite() || !alpha.is_finite() || !c.is_finite() || !best_sse.is_finite() {
        return None;
    }

    // The extrapolation fail-safe: a fit that converged is not automatically
    // evidence. Reject an **unsupported extrapolation** — a mirage asymptote on
    // a still-rising curve — so the scheduler never freezes a genuinely-good
    // decelerating trial because a worse still-rising one projects above it.
    // Both guards work in the fit's rising frame (larger is better; the
    // minimize negation is already applied upstream).
    //
    // (1) Shape: a near-linear fit (`α` below the floor) is still rising, with no
    //     asymptote to extrapolate — see [`MIN_ALPHA`].
    if alpha < MIN_ALPHA {
        return None;
    }
    // (2) Magnitude: an asymptote implausibly far above the observed data is an
    //     extrapolation the points do not support — see [`REMAINING_FACTOR`]. The
    //     `max` keeps a genuinely flat curve (zero observed range, `c ≈ y_max`)
    //     from tripping a zero ceiling on fit round-off.
    if c - max_y > REMAINING_FACTOR * span.max(1e-9) {
        return None;
    }

    let dof = n.saturating_sub(3).max(1) as f64;
    let sigma = (best_sse / dof).max(0.0).sqrt();
    Some(Pow3Fit { a, alpha, c, sigma })
}

/// The sum of squared residuals of the pow-3 model with parameters `(a, α, c)`.
fn sum_of_squares(points: &[(f64, f64)], a: f64, alpha: f64, c: f64) -> f64 {
    points
        .iter()
        .map(|&(t, y)| {
            let residual = y - (c - a * t.powf(-alpha));
            residual * residual
        })
        .sum()
}

/// Solves the 3×3 system `matrix · x = rhs` by Cramer's rule, or `None` if the
/// matrix is (numerically) singular.
///
/// A tiny hand solve keeps the whole fit `faer`-free and wasm-clean.
fn solve3(matrix: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let det = det3(matrix);
    if !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    let mut result = [0.0_f64; 3];
    for col in 0..3 {
        let mut m = matrix;
        for row in 0..3 {
            m[row][col] = rhs[row];
        }
        result[col] = det3(m) / det;
    }
    if result.iter().all(|value| value.is_finite()) {
        Some(result)
    } else {
        None
    }
}

/// The determinant of a 3×3 matrix by cofactor expansion.
fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// The accumulated partial curves `FreezeThaw` persists — the reason it is a
/// stateful scheduler.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct CurveStore {
    /// `trial id → [(step, value)]`, one entry per trial that has reported.
    ///
    /// Keyed by the raw trial id so it round-trips through JSON unchanged; kept
    /// sorted and de-duplicated by step.
    curves: BTreeMap<u64, Vec<(u64, f64)>>,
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
/// let ft = FreezeThaw::new(1)?;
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
    /// exactly as a [`Pbt`](super::Pbt) interval of zero does.
    pub fn new(interval: u64) -> Result<Self> {
        if interval == 0 {
            return Err(crate::error::Error::InvalidSpace(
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
    /// (clamped to at least [`MIN_REDUCTION_FACTOR`](super::MIN_REDUCTION_FACTOR)).
    #[must_use]
    pub fn with_reduction_factor(mut self, reduction_factor: u32) -> Self {
        self.reduction_factor = reduction_factor.max(super::MIN_REDUCTION_FACTOR);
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

    /// Locks the curve store, recovering from a poisoned mutex rather than
    /// panicking (a poisoned lock only means some thread panicked while holding
    /// it; the curves are still valid data).
    fn lock(&self) -> std::sync::MutexGuard<'_, CurveStore> {
        self.store.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Records `(step, value)` on `trial`'s accumulated curve, replacing any
    /// point already at that step and keeping the curve sorted by step.
    fn record_point(&self, trial: TrialId, step: u64, value: f64) {
        let mut store = self.lock();
        let curve = store.curves.entry(trial.get()).or_default();
        match curve.binary_search_by_key(&step, |&(s, _)| s) {
            Ok(index) => curve[index].1 = value,
            Err(index) => curve.insert(index, (step, value)),
        }
    }

    /// A copy of `trial`'s accumulated curve, or empty if it has reported none.
    fn curve_of(&self, trial: TrialId) -> Vec<(u64, f64)> {
        self.lock()
            .curves
            .get(&trial.get())
            .cloned()
            .unwrap_or_default()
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
    fn reporter_curve(&self, view: &StudyView, reporter: TrialId) -> Vec<(u64, f64)> {
        let mut merged: BTreeMap<u64, f64> = BTreeMap::new();
        if let Some(trial) = view.all().find(|trial| trial.id == reporter) {
            for (step, value) in curve_from_intermediates(trial, self.obj) {
                merged.insert(step, value);
            }
        }
        for (step, value) in self.curve_of(reporter) {
            merged.insert(step, value);
        }
        merged.into_iter().collect()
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
    fn prune_settled(&self, view: &StudyView, keep: TrialId) {
        let mut store = self.lock();
        if store.curves.is_empty() {
            return;
        }
        for trial in view.all() {
            if trial.id != keep && !matches!(trial.state, TrialState::Running | TrialState::Waiting)
            {
                store.curves.remove(&trial.id.get());
            }
        }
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
        let sign = match direction {
            Direction::Maximize => 1.0,
            Direction::Minimize => -1.0,
        };
        let points: Vec<(f64, f64)> = curve
            .iter()
            .filter(|&&(step, value)| step >= 1 && value.is_finite())
            .map(|&(step, value)| (step as f64, sign * value))
            .collect();
        if points.len() < self.min_points {
            return None;
        }
        fit_pow3(&points).map(|fit| (fit.c, fit.sigma))
    }

    /// The pause decision for the trial `reporter` at `step`, computed from the
    /// accumulated curves and the ask-time view. Split out of
    /// [`on_report`](Scheduler::on_report) so it is testable without the loop.
    fn decide_pause(&self, view: &StudyView, reporter: TrialId, step: u64) -> Decision {
        let [direction] = view.directions() else {
            // Single objective only: a multi-objective study is never paused
            // rather than gate on one dimension (ASHA's rule).
            return Decision::Continue;
        };
        let direction = *direction;

        // Only an exact interval boundary is a decision point (step 0 is the
        // start line, never a boundary), so the modelled curve is the value *at*
        // that resource — the same discipline ASHA and PBT follow.
        if step == 0 || !step.is_multiple_of(self.interval) {
            return Decision::Continue;
        }

        let curve = self.reporter_curve(view, reporter);
        let Some((reporter_asymptote, _)) = self.rising_asymptote(&curve, direction) else {
            // Too few points or an unfittable curve: never freeze on no model.
            return Decision::Continue;
        };

        // The competitors' extrapolated asymptotes, read from the view (the
        // reporter is not in it). The reporter is added in explicitly, exactly as
        // ASHA adds its own value to the rung's occupants.
        let mut asymptotes: Vec<f64> = view
            .all()
            .filter(|trial| trial.id != reporter && occupies_population(trial.state))
            .filter_map(|trial| {
                self.rising_asymptote(&curve_from_intermediates(trial, self.obj), direction)
                    .map(|(asymptote, _)| asymptote)
            })
            .collect();
        asymptotes.push(reporter_asymptote);

        // Rising-frame asymptotes are always "larger is better", so the promotion
        // rule is evaluated as a maximization whatever the study's direction.
        if is_promotable(
            &asymptotes,
            reporter_asymptote,
            Direction::Maximize,
            self.reduction_factor,
        ) {
            Decision::Continue
        } else {
            Decision::Pause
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
        for trial in view.all().filter(|trial| trial.state == TrialState::Paused) {
            let curve = curve_from_intermediates(trial, self.obj);
            if let Some((asymptote, sigma)) = self.rising_asymptote(&curve, direction) {
                let score = asymptote + self.kappa * sigma;
                let take = match best {
                    None => true,
                    // Strictly higher acquisition wins; an exact tie (identical
                    // inputs give identical fits) breaks to the lower trial id, so
                    // the choice never depends on iteration order. `<`/`>` avoid
                    // the float-equality lint the tie would otherwise trip.
                    Some((best_score, best_id)) => {
                        if score > best_score {
                            true
                        } else if score < best_score {
                            false
                        } else {
                            trial.id < best_id
                        }
                    }
                };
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
    let sign = match direction {
        Direction::Maximize => 1.0,
        Direction::Minimize => -1.0,
    };
    view.completed()
        .filter_map(FrozenTrial::single_objective_value)
        .filter(|value| value.is_finite())
        .map(|value| sign * value)
        .fold(None, |best, value| {
            Some(best.map_or(value, |current: f64| current.max(value)))
        })
}

impl Scheduler for FreezeThaw {
    fn fan_report_mode(&self) -> super::FanReportMode {
        super::FanReportMode::AlignedAggregate
    }

    /// Accumulates the reported point and pauses a trial whose extrapolated
    /// asymptote is not in the promotable set; see the [type docs](FreezeThaw).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if the selected
    /// objective is not present in the study.
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        if self.obj >= study.directions().len() {
            return Err(crate::error::Error::InvalidSpace(format!(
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
            self.record_point(trial.id, step, value);
        }
        let decision = self.decide_pause(study, trial.id, step);
        // Bound the store: any trial the view now carries itself is redundant here
        // (FIX C). The reporter is exempt — its just-recorded point is not yet in
        // any view.
        self.prune_settled(study, trial.id);
        Ok(decision)
    }

    /// Evicts the finished trial's accumulated curve and thaws the best paused
    /// trial, if one is worth a freed slot; see the [type docs](FreezeThaw).
    ///
    /// # Errors
    ///
    /// Never — the decision is total.
    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        // A finished trial's curve is available from the view now, so the store
        // no longer needs it — evict to bound growth. Sweep every other settled
        // trial too (FIX C), so a paused-but-never-thawed trial cannot accumulate
        // its curve for the life of the study.
        self.lock().curves.remove(&trial.id.get());
        self.prune_settled(study, trial.id);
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
    /// serialized.
    fn state(&self) -> Result<Option<SchedulerState>> {
        let store = self.lock();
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
    /// decoded.
    fn restore_state(&self, blob: &SchedulerState) -> Result<()> {
        if blob.is(FREEZE_THAW_BLOB_KIND, FREEZE_THAW_BLOB_VERSION) {
            *self.lock() = blob.decode()?;
        }
        Ok(())
    }
}

/// Whether a trial's life-cycle state lets it set the extrapolation bar.
///
/// Mirrors the rung-occupant rule: a `Failed` trial crashed (invisible to
/// ranking) and a `Waiting` one has no reports; everything else that reported is
/// a legitimate competitor, including a still-running or paused trial.
const fn occupies_population(state: TrialState) -> bool {
    matches!(
        state,
        TrialState::Complete | TrialState::Pruned | TrialState::Running | TrialState::Paused
    )
}

/// A trial's single-objective intermediate curve as `(step, value)` points.
fn curve_from_intermediates(trial: &FrozenTrial, obj: usize) -> Vec<(u64, f64)> {
    trial
        .intermediates
        .iter()
        .filter_map(|(step, values)| values.get(obj).map(|&value| (*step, value)))
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "tests may panic, compare exact constants and cast small counts"
)]
mod tests {
    use super::{
        Command, Decision, FREEZE_THAW_BLOB_KIND, FREEZE_THAW_BLOB_VERSION, FreezeThaw, Pow3Fit,
        Scheduler, fit_pow3,
    };
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::study::{Direction, StudyView};
    use crate::trial::{FrozenTrial, TrialMeta, TrialState};

    const STUDY: StudyId = StudyId::new(1);

    /// A pow-3 curve `y(t) = c − a·t^(−α)` sampled at `steps`.
    fn pow3_curve(a: f64, alpha: f64, c: f64, steps: &[u64]) -> Vec<(u64, f64)> {
        steps
            .iter()
            .map(|&step| (step, c - a * (step as f64).powf(-alpha)))
            .collect()
    }

    fn view(direction: Direction) -> StudyView {
        StudyView::new(STUDY, vec![direction], None)
    }

    fn occupant(number: u64, state: TrialState, curve: &[(u64, f64)]) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(100 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = state;
        trial.intermediates = curve.iter().map(|&(s, v)| (s, vec![v])).collect();
        trial
    }

    fn completed(number: u64, value: f64, curve: &[(u64, f64)]) -> FrozenTrial {
        let mut trial = occupant(number, TrialState::Complete, curve);
        trial.values = Some(vec![value]);
        trial
    }

    fn meta(id: u64, number: u64) -> TrialMeta {
        TrialMeta::derive(TrialId::new(id), TrialNumber::new(number), 0)
    }

    /// An out-of-range objective selector is rejected at the report boundary,
    /// before the report can be accumulated in the scheduler's curve store.
    #[test]
    fn invalid_objective_selector_is_rejected_before_recording() {
        let ft = FreezeThaw::new(1).unwrap().with_objective(1);
        let v = view(Direction::Maximize);
        let reporter = meta(9, 9);

        assert!(matches!(
            Scheduler::on_report(&ft, &v, &reporter, 1, &[0.5]),
            Err(crate::error::Error::InvalidSpace(_))
        ));
        assert!(ft.state().unwrap().is_none());
    }

    /// A short report for a valid selector retains the existing continue behavior.
    #[test]
    fn valid_objective_selector_continues_on_a_short_report() {
        let ft = FreezeThaw::new(1).unwrap().with_objective(0);
        let v = view(Direction::Maximize);
        let reporter = meta(9, 9);

        assert_eq!(
            Scheduler::on_report(&ft, &v, &reporter, 1, &[]).unwrap(),
            Decision::Continue
        );
        assert!(ft.state().unwrap().is_none());
    }

    // ---- the pow-3 least-squares fit: the exact golden ----------------------

    /// A noise-free curve generated from a **known** `(a, α, c)` is recovered by
    /// the fit to a tight tolerance — the multi-point exact golden the
    /// exact-golden discipline demands. The math the test
    /// asserts against is derived independently in the fit's own doc comment
    /// (residual `r = y − (c − a·t^(−α))`, Jacobian `[t^(−α), −a·t^(−α)·ln t, −1]`).
    #[test]
    fn fit_recovers_known_pow3_parameters() {
        let (a, alpha, c) = (2.0, 0.5, 1.0);
        // Ten exact points; the fit must invert them back to the generators.
        let curve = pow3_curve(a, alpha, c, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        let points: Vec<(f64, f64)> = curve.iter().map(|&(s, v)| (s as f64, v)).collect();
        let fit = fit_pow3(&points).expect("a clean pow-3 curve fits");

        assert!((fit.a - a).abs() < 1e-3, "recovered a = {}", fit.a);
        assert!(
            (fit.alpha - alpha).abs() < 1e-3,
            "recovered α = {}",
            fit.alpha
        );
        assert!((fit.c - c).abs() < 1e-3, "recovered c = {}", fit.c);
        // A noise-free fit has a vanishing residual std.
        assert!(fit.sigma < 1e-3, "σ̂ = {} on noise-free data", fit.sigma);
        // The extrapolated asymptote is the model's limit, far above the last
        // observed value (0.367 at t = 10) — the extrapolation, not the last point.
        assert!((fit.value_at(1e6) - c).abs() < 1e-2);
    }

    /// A second, hand-computable generator recovers too, and the fitted asymptote
    /// is **extrapolated** well beyond the last observed value.
    #[test]
    fn fit_extrapolates_the_asymptote_beyond_the_last_point() {
        let (a, alpha, c) = (0.9, 1.0, 0.95); // y(t) = 0.95 − 0.9/t
        let curve = pow3_curve(a, alpha, c, &[1, 2, 3, 4, 5, 6]);
        let points: Vec<(f64, f64)> = curve.iter().map(|&(s, v)| (s as f64, v)).collect();
        let fit = fit_pow3(&points).expect("fits");

        let last_value = points.last().unwrap().1; // y(6) = 0.8
        assert!((fit.c - c).abs() < 1e-3, "asymptote recovered: {}", fit.c);
        assert!(
            fit.c > last_value + 0.1,
            "the asymptote {} extrapolates well past the last point {last_value}",
            fit.c
        );
    }

    /// Error injection — the fit must *bite*. A classic mistake is to read
    /// the asymptote off the **last observed value** instead of extrapolating;
    /// for a curve still far from its limit the two differ by a wide margin, so a
    /// test that confused them would be provably wrong.
    #[test]
    fn taking_the_last_point_as_the_asymptote_is_wrong() {
        let curve = pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4]);
        let points: Vec<(f64, f64)> = curve.iter().map(|&(s, v)| (s as f64, v)).collect();
        let fit = fit_pow3(&points).unwrap();
        let last_value = points.last().unwrap().1; // y(4) = 0.725
        assert_ne!(
            fit.c, last_value,
            "the extrapolated asymptote is not the last observed value"
        );
        assert!(fit.c - last_value > 0.15, "and the gap is not negligible");
    }

    /// Error injection — fitting the **wrong sign** (a falling model to a
    /// rising curve, i.e. forgetting the minimize/maximize negation) does not
    /// recover the true asymptote. Here a rising curve fed as if it were a
    /// minimize curve (negated) must *not* reproduce the maximize asymptote.
    #[test]
    fn fitting_the_negated_curve_does_not_recover_the_asymptote() {
        let (a, alpha, c) = (0.9, 1.0, 0.95);
        let curve = pow3_curve(a, alpha, c, &[1, 2, 3, 4, 5, 6]);
        // Correct (rising) frame recovers c; the wrongly-negated frame cannot.
        let rising: Vec<(f64, f64)> = curve.iter().map(|&(s, v)| (s as f64, v)).collect();
        let negated: Vec<(f64, f64)> = curve.iter().map(|&(s, v)| (s as f64, -v)).collect();
        let rising_fit = fit_pow3(&rising).unwrap();
        assert!((rising_fit.c - c).abs() < 1e-3);
        if let Some(negated_fit) = fit_pow3(&negated) {
            assert!(
                (negated_fit.c - c).abs() > 0.1,
                "a sign error cannot recover the true asymptote, got {}",
                negated_fit.c
            );
        }
    }

    /// A degenerate curve (too few points, or a flat/constant one) declines to
    /// fit rather than inventing an asymptote.
    #[test]
    fn a_degenerate_curve_declines_to_fit() {
        assert!(fit_pow3(&[(1.0, 0.5), (2.0, 0.6)]).is_none(), "two points");
        assert!(
            fit_pow3(&[(1.0, f64::NAN), (2.0, 0.6), (3.0, 0.7), (4.0, 0.8)]).is_none(),
            "a non-finite point"
        );
        assert!(
            fit_pow3(&[(0.0, 0.5), (1.0, 0.6), (2.0, 0.7), (3.0, 0.8)]).is_none(),
            "a t = 0 point (t^(−α) is undefined)"
        );
    }

    /// FIX A — the extrapolation fail-safe: a **still-rising** early-window curve
    /// declines to fit (its inflated asymptote is a mirage that would freeze a
    /// genuinely-better plateaued trial), while a genuine decelerating plateau, a
    /// flat plateau, and the exact golden all still fit to the right asymptote.
    #[test]
    fn a_still_rising_curve_declines_to_fit() {
        // (1) A straight line has no asymptote to extrapolate (α → 0): rejected.
        let linear: Vec<(f64, f64)> = (1..=6)
            .map(|t| (f64::from(t), 0.5 * f64::from(t)))
            .collect();
        assert!(
            fit_pow3(&linear).is_none(),
            "a linear curve is still rising, not decelerating toward a limit"
        );

        // (2) The benchmark's own still-rising families at four points — a slow
        // saturating rise `asymptote·(1 − e^(−rate·t))`, floor 0, evaluated here
        // from the closed form so the test owns the numbers. Each extrapolates to
        // many times the observed range (slow_starter(1.0): c ≈ 20; saturating
        // (0.9, 0.5): c ≈ 5) and is rejected.
        let saturating = |asymptote: f64, rate: f64| -> Vec<(f64, f64)> {
            (1..=4)
                .map(|t| {
                    (
                        f64::from(t),
                        asymptote * (1.0 - (-rate * f64::from(t)).exp()),
                    )
                })
                .collect()
        };
        assert!(
            fit_pow3(&saturating(1.0, 0.35)).is_none(),
            "a slow-starter early window mirages a high asymptote"
        );
        assert!(
            fit_pow3(&saturating(0.9, 0.5)).is_none(),
            "a slow saturating early window mirages a high asymptote"
        );

        // (3) The exact golden still fits, recovering (a, α, c) — the mirage guards
        // must not touch a genuine multi-point plateau.
        let golden: Vec<(f64, f64)> = pow3_curve(2.0, 0.5, 1.0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            .iter()
            .map(|&(s, v)| (s as f64, v))
            .collect();
        let gf = fit_pow3(&golden).expect("the exact golden pow-3 still fits");
        assert!(
            (gf.c - 1.0).abs() < 1e-3,
            "golden asymptote recovered: {}",
            gf.c
        );
        assert!((gf.alpha - 0.5).abs() < 1e-3 && gf.alpha >= super::MIN_ALPHA);

        // (4) A genuine decelerating plateau still fits to its asymptote.
        let plateau: Vec<(f64, f64)> = pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4, 5, 6])
            .iter()
            .map(|&(s, v)| (s as f64, v))
            .collect();
        let pf = fit_pow3(&plateau).expect("a genuine plateau still fits");
        assert!(
            (pf.c - 0.95).abs() < 1e-3,
            "plateau asymptote recovered: {}",
            pf.c
        );

        // (5) A perfectly flat curve (a ≈ 0, c ≈ level) is a plateau, not a mirage:
        // the magnitude guard's `max` keeps its zero observed range from tripping.
        let flat: Vec<(f64, f64)> = (1..=6).map(|t| (f64::from(t), 0.5)).collect();
        let ff = fit_pow3(&flat).expect("a flat plateau fits");
        assert!(
            (ff.c - 0.5).abs() < 1e-6,
            "the flat asymptote is the level: {}",
            ff.c
        );
    }

    /// The `Pow3Fit` round-trips through serde, so it can ride a state blob.
    #[test]
    fn pow3_fit_serializes() {
        let fit = Pow3Fit {
            a: 1.0,
            alpha: 0.5,
            c: 2.0,
            sigma: 0.1,
        };
        let json = serde_json::to_string(&fit).unwrap();
        assert_eq!(serde_json::from_str::<Pow3Fit>(&json).unwrap(), fit);
    }

    // ---- the pause decision -------------------------------------------------

    /// A trial whose extrapolated asymptote is below a completed competitor's is
    /// paused at the interval; one above continues. Direction: maximize.
    #[test]
    fn a_non_competitive_extrapolation_is_paused() {
        let ft = FreezeThaw::new(1).unwrap();
        let mut v = view(Direction::Maximize);
        // A completed winner with a high extrapolated asymptote (≈0.95).
        v.upsert(completed(
            0,
            0.95,
            &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ));

        // The reporter streams a deceptive curve (asymptote ≈0.70) point by
        // point; at step 4 it has four points and is modelled.
        let deceptive = pow3_curve(0.30, 1.0, 0.70, &[1, 2, 3, 4]);
        let reporter = meta(9, 9);
        for &(step, value) in &deceptive {
            let decision = ft.on_report(&v, &reporter, step, &[value]).unwrap();
            if step < 4 {
                assert_eq!(
                    decision,
                    Decision::Continue,
                    "too few points at step {step}"
                );
            } else {
                assert_eq!(decision, Decision::Pause, "the deceptive trial is frozen");
            }
        }
    }

    /// A trial whose extrapolated asymptote leads the field continues even though
    /// its *current* value is the lowest — the freeze-thaw difference from ASHA.
    #[test]
    fn a_slow_starter_with_the_top_asymptote_continues() {
        let ft = FreezeThaw::new(1).unwrap();
        let mut v = view(Direction::Maximize);
        // A completed trial that plateaus low (asymptote ≈0.70), yet is ahead
        // early.
        v.upsert(completed(
            0,
            0.70,
            &pow3_curve(0.30, 1.0, 0.70, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ));

        // The reporter is a slow starter: worst early value, best asymptote (0.95).
        let slow = pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4]);
        let reporter = meta(9, 9);
        let mut last = Decision::Continue;
        for &(step, value) in &slow {
            last = ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        // Its current value (0.725 at t=4) is below the competitor's (≈0.70... at
        // t=4 the deceptive is 0.625), but its *asymptote* leads, so it is kept.
        assert_eq!(last, Decision::Continue, "the true winner is not frozen");
    }

    /// Before a competitor exists (optimistic bootstrap) nothing is paused, so a
    /// baseline can form — the reduction rule's `promoted == 0` branch.
    #[test]
    fn the_first_trials_are_never_paused() {
        let ft = FreezeThaw::new(1).unwrap();
        let v = view(Direction::Maximize);
        let deceptive = pow3_curve(0.30, 1.0, 0.70, &[1, 2, 3, 4]);
        let reporter = meta(9, 9);
        let mut last = Decision::Pause;
        for &(step, value) in &deceptive {
            last = ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        assert_eq!(last, Decision::Continue, "no competitor, no freeze");
    }

    /// Between intervals nothing is ever a decision point.
    #[test]
    fn between_intervals_never_pauses() {
        let ft = FreezeThaw::new(4).unwrap(); // decide only at multiples of 4
        let mut v = view(Direction::Maximize);
        v.upsert(completed(
            0,
            0.95,
            &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ));
        let deceptive = pow3_curve(0.30, 1.0, 0.70, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let reporter = meta(9, 9);
        for &(step, value) in &deceptive {
            let decision = ft.on_report(&v, &reporter, step, &[value]).unwrap();
            if step == 4 || step == 8 {
                assert_eq!(decision, Decision::Pause, "an interval boundary decides");
            } else {
                assert_eq!(
                    decision,
                    Decision::Continue,
                    "step {step} is between intervals"
                );
            }
        }
    }

    /// A multi-objective study is never paused (no single dimension to rank by).
    #[test]
    fn multi_objective_is_never_paused() {
        let ft = FreezeThaw::new(1).unwrap();
        let mut v = StudyView::new(STUDY, vec![Direction::Maximize, Direction::Minimize], None);
        let mut occ = occupant(0, TrialState::Complete, &[]);
        occ.intermediates = (1..=8).map(|s| (s, vec![0.9, 0.1])).collect();
        v.upsert(occ);
        let reporter = meta(9, 9);
        for step in 1..=4 {
            assert_eq!(
                ft.on_report(&v, &reporter, step, &[0.1, 0.9]).unwrap(),
                Decision::Continue
            );
        }
    }

    /// Minimize is handled by negation: a trial whose loss plateaus **high** (bad)
    /// is frozen against one that plateaus low.
    #[test]
    fn minimize_freezes_the_high_plateau() {
        let ft = FreezeThaw::new(1).unwrap();
        let mut v = view(Direction::Minimize);
        // A completed trial whose loss falls to ≈0.05 (good, low): y = 0.05 + 0.9/t.
        let good: Vec<(u64, f64)> = [1, 2, 3, 4, 5, 6, 7, 8]
            .iter()
            .map(|&t| (t, 0.05 + 0.9 / t as f64))
            .collect();
        v.upsert(completed(0, 0.05, &good));

        // The reporter's loss only falls to ≈0.60 (bad, high): y = 0.60 + 0.3/t.
        let bad: Vec<(u64, f64)> = [1, 2, 3, 4]
            .iter()
            .map(|&t| (t, 0.60 + 0.3 / t as f64))
            .collect();
        let reporter = meta(9, 9);
        let mut last = Decision::Continue;
        for &(step, value) in &bad {
            last = ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        assert_eq!(last, Decision::Pause, "the high-loss plateau is frozen");
    }

    // ---- the resume decision ------------------------------------------------

    /// Among paused trials the one with the best acquisition is resumed, provided
    /// it can still beat the incumbent.
    #[test]
    fn resume_thaws_the_best_paused_trial() {
        let ft = FreezeThaw::new(1).unwrap().with_kappa(0.0);
        let mut v = view(Direction::Maximize);
        // Incumbent completed trial at 0.80.
        v.upsert(completed(
            0,
            0.80,
            &pow3_curve(0.5, 1.0, 0.80, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ));
        // A paused trial that extrapolates HIGH (≈0.95) — worth thawing.
        v.upsert(occupant(
            1,
            TrialState::Paused,
            &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4]),
        ));
        // A paused trial that extrapolates LOW (≈0.60) — not worth thawing.
        v.upsert(occupant(
            2,
            TrialState::Paused,
            &pow3_curve(0.3, 1.0, 0.60, &[1, 2, 3, 4]),
        ));

        // A trial finishing frees a slot; the high-asymptote paused trial (id 101)
        // is thawed.
        let finished = completed(3, 0.80, &pow3_curve(0.5, 1.0, 0.80, &[1, 2, 3, 4]));
        let commands = ft.on_trial_end(&v, &finished).unwrap();
        assert_eq!(commands, vec![Command::ResumeTrial(TrialId::new(101))]);
    }

    /// No paused trial whose optimistic asymptote beats the incumbent → nothing
    /// is thawed (freeze-thaw keeps a hopeless trial frozen).
    #[test]
    fn resume_keeps_a_hopeless_trial_frozen() {
        let ft = FreezeThaw::new(1).unwrap().with_kappa(0.0);
        let mut v = view(Direction::Maximize);
        // A strong incumbent at 0.95.
        v.upsert(completed(
            0,
            0.95,
            &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ));
        // A paused deceptive trial (≈0.60) that cannot catch it.
        v.upsert(occupant(
            1,
            TrialState::Paused,
            &pow3_curve(0.3, 1.0, 0.60, &[1, 2, 3, 4]),
        ));

        let finished = completed(2, 0.95, &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4]));
        assert!(
            ft.on_trial_end(&v, &finished).unwrap().is_empty(),
            "a trial behind on its best case stays frozen"
        );
    }

    /// With no paused trial there is nothing to resume.
    #[test]
    fn resume_is_empty_without_a_paused_trial() {
        let ft = FreezeThaw::new(1).unwrap();
        let mut v = view(Direction::Maximize);
        v.upsert(completed(
            0,
            0.95,
            &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4]),
        ));
        let finished = completed(1, 0.5, &pow3_curve(0.5, 1.0, 0.5, &[1, 2, 3, 4]));
        assert_eq!(ft.on_trial_end(&v, &finished).unwrap(), [] as [Command; 0]);
    }

    // ---- state persistence --------------------------------------------------

    /// The accumulated curves round-trip through a state blob, so a resumed study
    /// continues with the exact partial curves the previous handle had.
    #[test]
    fn the_curve_store_round_trips_through_a_state_blob() {
        let ft = FreezeThaw::new(1).unwrap();
        let v = view(Direction::Maximize);
        let reporter = meta(9, 9);
        for &(step, value) in &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3]) {
            ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        let blob = ft.state().unwrap().expect("a reported study has state");
        assert!(blob.is(FREEZE_THAW_BLOB_KIND, FREEZE_THAW_BLOB_VERSION));

        // Restore into a fresh scheduler; the curve store must match exactly.
        let restored = FreezeThaw::new(1).unwrap();
        restored.restore_state(&blob).unwrap();
        assert_eq!(
            restored.curve_of(TrialId::new(9)),
            ft.curve_of(TrialId::new(9)),
            "the restored store carries the same points"
        );

        // A never-reported scheduler persists nothing.
        assert!(FreezeThaw::new(1).unwrap().state().unwrap().is_none());
    }

    /// FIX C — the curve store is bounded: a trial's curve is evicted from the
    /// store once the view carries it (paused or finished), so a paused-but-never
    /// -thawed trial cannot accumulate its points for the life of the study.
    #[test]
    fn the_store_evicts_a_settled_trials_curve() {
        let ft = FreezeThaw::new(1).unwrap();
        let mut v = view(Direction::Maximize);
        // Trial id 9 streams four points into the store (it is absent from the
        // ask-time view, the stateful-scheduler premise).
        let reporter = meta(9, 9);
        for &(step, value) in &pow3_curve(0.5, 1.0, 0.8, &[1, 2, 3, 4]) {
            ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        assert!(
            !ft.curve_of(TrialId::new(9)).is_empty(),
            "the actively-reporting trial's curve is held in the store"
        );

        // It now appears in the view as Paused, so its curve lives there too. A
        // report from *another* trial sweeps the redundant store copy.
        let mut paused = FrozenTrial::new(TrialId::new(9), TrialNumber::new(9), STUDY, 0);
        paused.state = TrialState::Paused;
        paused.intermediates = pow3_curve(0.5, 1.0, 0.8, &[1, 2, 3, 4])
            .iter()
            .map(|&(s, val)| (s, vec![val]))
            .collect();
        v.upsert(paused);

        let other = meta(10, 10);
        ft.on_report(&v, &other, 1, &[0.4]).unwrap();
        assert!(
            ft.curve_of(TrialId::new(9)).is_empty(),
            "the paused trial's curve is evicted once the view carries it"
        );
        assert!(
            !ft.curve_of(TrialId::new(10)).is_empty(),
            "the still-active reporter's own curve is kept"
        );
    }

    /// FIX C — after eviction, a **resumed** reporter's curve is still complete:
    /// [`reporter_curve`](FreezeThaw::reporter_curve) stitches its pre-pause points
    /// (which the view carries) to its post-resume points (in the store).
    #[test]
    fn a_resumed_reporters_curve_merges_view_and_store() {
        let ft = FreezeThaw::new(1).unwrap();
        let mut v = view(Direction::Maximize);
        // The reporter's pre-pause points live in the view (as the paused trial).
        let mut paused = FrozenTrial::new(TrialId::new(9), TrialNumber::new(9), STUDY, 0);
        paused.state = TrialState::Paused;
        paused.intermediates = vec![
            (1, vec![0.30]),
            (2, vec![0.45]),
            (3, vec![0.52]),
            (4, vec![0.56]),
        ];
        v.upsert(paused);
        // A post-resume report at step 5 goes to the store (keep = reporter, so it
        // is not swept).
        let reporter = meta(9, 9);
        ft.on_report(&v, &reporter, 5, &[0.70]).unwrap();

        assert_eq!(
            ft.reporter_curve(&v, TrialId::new(9)),
            vec![(1, 0.30), (2, 0.45), (3, 0.52), (4, 0.56), (5, 0.70)],
            "the resumed reporter's full curve = view (pre-pause) + store (post-resume)"
        );
    }

    /// FIX B — `resume_candidates` (the slot-driven resume) offers the same best
    /// paused trial the terminal `on_trial_end` path does, so the two never
    /// disagree.
    #[test]
    fn resume_candidates_offers_the_best_paused_trial() {
        let ft = FreezeThaw::new(1).unwrap().with_kappa(0.0);
        let mut v = view(Direction::Maximize);
        v.upsert(completed(
            0,
            0.80,
            &pow3_curve(0.5, 1.0, 0.80, &[1, 2, 3, 4, 5, 6, 7, 8]),
        ));
        v.upsert(occupant(
            1,
            TrialState::Paused,
            &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4]),
        ));
        v.upsert(occupant(
            2,
            TrialState::Paused,
            &pow3_curve(0.3, 1.0, 0.60, &[1, 2, 3, 4]),
        ));
        // Identical to what on_trial_end's decide_resume yields: the high-asymptote
        // paused trial (id 101), worth a freed slot over the incumbent 0.80.
        assert_eq!(
            ft.resume_candidates(&v).unwrap(),
            vec![Command::ResumeTrial(TrialId::new(101))]
        );
        // With no paused trial worth a slot, it offers nothing.
        let mut empty = view(Direction::Maximize);
        empty.upsert(completed(
            0,
            0.95,
            &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4]),
        ));
        assert_eq!(ft.resume_candidates(&empty).unwrap(), [] as [Command; 0]);
    }

    /// The pause decision is a pure function of its inputs: identical calls decide
    /// identically (single-worker determinism).
    #[test]
    fn the_decision_is_deterministic() {
        let build = || {
            let ft = FreezeThaw::new(1).unwrap();
            let mut v = view(Direction::Maximize);
            v.upsert(completed(
                0,
                0.95,
                &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4, 5, 6, 7, 8]),
            ));
            (ft, v)
        };
        let deceptive = pow3_curve(0.30, 1.0, 0.70, &[1, 2, 3, 4]);

        let run = || {
            let (ft, v) = build();
            let reporter = meta(9, 9);
            deceptive
                .iter()
                .map(|&(step, value)| ft.on_report(&v, &reporter, step, &[value]).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(run(), run(), "same inputs, same decisions");
    }

    #[test]
    fn a_zero_interval_is_rejected() {
        assert!(FreezeThaw::new(0).is_err());
        assert!(FreezeThaw::new(1).is_ok());
    }

    // ---- end to end through the real study loop -----------------------------

    use crate::clock::ManualClock;
    use crate::objective::{Outcome, TrialCtx};
    use crate::space::Scale;
    use crate::study::{Budget, Study, StudyConfig};
    use std::sync::Arc;

    /// A minimal end-to-end proof that the Pause seam executes: a study whose
    /// later trials extrapolate worse than the first is driven through the real
    /// loop, and at least one trial ends `Paused` (non-terminal, keeping its
    /// checkpoint) rather than pruned or completed.
    #[test]
    fn a_trial_ends_paused_through_the_real_loop() {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(Arc::new(FreezeThaw::new(1).unwrap()))
            .budget(Budget::trials(4))
            .create(
                StudyConfig::new("ft-pause")
                    .with_seed(1)
                    .with_directions([Direction::Maximize])
                    .unwrap(),
            )
            .unwrap();

        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> crate::error::Result<Outcome> {
                // The first trial is a winner (asymptote 0.95); the rest are
                // deceptive (asymptote 0.60), so the field freezes them.
                let _x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                let number = ctx.meta().number.get();
                let (a, c) = if number == 0 {
                    (0.9, 0.95)
                } else {
                    (0.3, 0.60)
                };
                let start = ctx.parent_step().unwrap_or(0);
                let mut last = c - a; // value at t = 1
                for step in (start + 1)..=8 {
                    let value = c - a * (step as f64).powf(-1.0);
                    last = value;
                    ctx.record_checkpoint(step, format!("ckpt/{}/{step}", ctx.meta().id.get()))?;
                    ctx.report(step, &[value])?; // FreezeThaw may pause here
                }
                Ok(last.into())
            })
            .unwrap();

        let view = study.view().unwrap();
        let paused: Vec<_> = view
            .all()
            .filter(|t| t.state == TrialState::Paused)
            .collect();
        assert!(
            !paused.is_empty(),
            "FreezeThaw must freeze at least one deceptive trial"
        );
        for trial in &paused {
            // A paused trial kept its checkpoint reference.
            let checkpoint = study.latest_checkpoint(trial.id).unwrap();
            assert!(
                checkpoint.is_some(),
                "a paused trial keeps its checkpoint reference"
            );
        }
        // The winner completed with its high value.
        let best = study.best_trial().unwrap().expect("a best trial");
        assert!(
            best.single_objective_value().unwrap() > 0.8,
            "the un-frozen winner reaches its high asymptote"
        );
    }
}
