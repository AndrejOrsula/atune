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
mod policy;
mod pow3;

#[cfg(doc)]
use super::{Command, Decision, Scheduler};

pub use policy::{
    DEFAULT_FREEZE_FACTOR, DEFAULT_KAPPA, DEFAULT_MIN_POINTS, FREEZE_THAW_BLOB_KIND,
    FREEZE_THAW_BLOB_VERSION, FreezeThaw,
};
pub use pow3::{MIN_ALPHA, Pow3Fit, REMAINING_FACTOR, fit_pow3};

#[cfg(test)]
#[expect(clippy::cast_precision_loss, reason = "tests cast small counts")]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests;
