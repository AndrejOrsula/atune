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
mod tests {
    use super::pow3;
    use super::{FREEZE_THAW_BLOB_KIND, FREEZE_THAW_BLOB_VERSION};
    use crate::direction::Direction;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::{Command, Decision, FreezeThaw, Pow3Fit, Scheduler};
    use crate::storage::StateBlob;
    use crate::trial::{FrozenTrial, TrialMeta, TrialState};
    use crate::view::StudyView;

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
        TrialMeta::new_with_study_seed(TrialId::new(id), TrialNumber::new(number), 0)
    }

    /// An out-of-range objective selector is rejected at the report boundary,
    /// before the report can be accumulated in the scheduler's curve store.
    #[test]
    fn invalid_objective_selector_is_rejected_before_recording() {
        let ft = FreezeThaw::try_new(1).unwrap().with_objective(1);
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
        let ft = FreezeThaw::try_new(1).unwrap().with_objective(0);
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
        let fit = pow3::fit_pow3(&points).expect("a clean pow-3 curve fits");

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
        let fit = pow3::fit_pow3(&points).expect("fits");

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
        let fit = pow3::fit_pow3(&points).unwrap();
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
        let rising_fit = pow3::fit_pow3(&rising).unwrap();
        assert!((rising_fit.c - c).abs() < 1e-3);
        if let Some(negated_fit) = pow3::fit_pow3(&negated) {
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
        assert!(
            pow3::fit_pow3(&[(1.0, 0.5), (2.0, 0.6)]).is_none(),
            "two points"
        );
        assert!(
            pow3::fit_pow3(&[(1.0, f64::NAN), (2.0, 0.6), (3.0, 0.7), (4.0, 0.8)]).is_none(),
            "a non-finite point"
        );
        assert!(
            pow3::fit_pow3(&[(0.0, 0.5), (1.0, 0.6), (2.0, 0.7), (3.0, 0.8)]).is_none(),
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
            pow3::fit_pow3(&linear).is_none(),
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
            pow3::fit_pow3(&saturating(1.0, 0.35)).is_none(),
            "a slow-starter early window mirages a high asymptote"
        );
        assert!(
            pow3::fit_pow3(&saturating(0.9, 0.5)).is_none(),
            "a slow saturating early window mirages a high asymptote"
        );

        // (3) The exact golden still fits, recovering (a, α, c) — the mirage guards
        // must not touch a genuine multi-point plateau.
        let golden: Vec<(f64, f64)> = pow3_curve(2.0, 0.5, 1.0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            .iter()
            .map(|&(s, v)| (s as f64, v))
            .collect();
        let gf = pow3::fit_pow3(&golden).expect("the exact golden pow-3 still fits");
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
        let pf = pow3::fit_pow3(&plateau).expect("a genuine plateau still fits");
        assert!(
            (pf.c - 0.95).abs() < 1e-3,
            "plateau asymptote recovered: {}",
            pf.c
        );

        // (5) A perfectly flat curve (a ≈ 0, c ≈ level) is a plateau, not a mirage:
        // the magnitude guard's `max` keeps its zero observed range from tripping.
        let flat: Vec<(f64, f64)> = (1..=6).map(|t| (f64::from(t), 0.5)).collect();
        let ff = pow3::fit_pow3(&flat).expect("a flat plateau fits");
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
        let ft = FreezeThaw::try_new(1).unwrap();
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
        let ft = FreezeThaw::try_new(1).unwrap();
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
        let ft = FreezeThaw::try_new(1).unwrap();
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
        let ft = FreezeThaw::try_new(4).unwrap(); // decide only at multiples of 4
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
        let ft = FreezeThaw::try_new(1).unwrap();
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
        let ft = FreezeThaw::try_new(1).unwrap();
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
        let ft = FreezeThaw::try_new(1).unwrap().with_kappa(0.0);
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
        let ft = FreezeThaw::try_new(1).unwrap().with_kappa(0.0);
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
        let ft = FreezeThaw::try_new(1).unwrap();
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
        let ft = FreezeThaw::try_new(1).unwrap();
        let v = view(Direction::Maximize);
        let reporter = meta(9, 9);
        for &(step, value) in &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3]) {
            ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        let blob = ft.state().unwrap().expect("a reported study has state");
        assert!(blob.is(FREEZE_THAW_BLOB_KIND, FREEZE_THAW_BLOB_VERSION));

        // Restore into a fresh scheduler; the curve store must match exactly.
        let restored = FreezeThaw::try_new(1).unwrap();
        restored.restore_state(&blob).unwrap();
        assert_eq!(
            restored.curve_of(TrialId::new(9)).unwrap(),
            ft.curve_of(TrialId::new(9)).unwrap(),
            "the restored store carries the same points"
        );

        // A never-reported scheduler persists nothing.
        assert!(FreezeThaw::try_new(1).unwrap().state().unwrap().is_none());
    }

    /// Finite curves encode byte-identically to plain `serde_json` (the
    /// non-finite refusal changes no finite blob). The text is pinned from the
    /// encoder as it was before that refusal existed.
    #[test]
    fn the_curve_store_encodes_byte_identically() {
        let ft = FreezeThaw::try_new(1).unwrap();
        let v = view(Direction::Maximize);
        let reporter = meta(9, 9);
        for (step, value) in [(1, 0.5), (2, 0.1 + 0.2), (4, -1e-300)] {
            ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        let blob = ft.state().unwrap().expect("a reported study has state");
        assert_eq!(
            blob.data,
            serde_json::to_value(&*ft.lock().unwrap()).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&blob.data).unwrap(),
            r#"{"curves":{"9":[[1,0.5],[2,0.30000000000000004],[4,-1e-300]]}}"#
        );
    }

    #[test]
    fn restore_rejects_wrong_kind_and_version_without_losing_state() {
        let ft = FreezeThaw::try_new(1).unwrap();
        let v = view(Direction::Maximize);
        let reporter = meta(9, 9);
        for &(step, value) in &pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3]) {
            ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        let before = ft.state().unwrap().expect("reported curve store");

        let wrong_kind = StateBlob::new(
            "another.scheduler",
            FREEZE_THAW_BLOB_VERSION,
            before.data.clone(),
        );
        assert!(matches!(
            ft.restore_state(&wrong_kind),
            Err(crate::error::Error::Incompatible { .. })
        ));
        assert_eq!(ft.state().unwrap(), Some(before.clone()));

        let wrong_version = StateBlob::new(
            FREEZE_THAW_BLOB_KIND,
            FREEZE_THAW_BLOB_VERSION + 1,
            before.data.clone(),
        );
        assert!(matches!(
            ft.restore_state(&wrong_version),
            Err(crate::error::Error::Incompatible { .. })
        ));
        assert_eq!(ft.state().unwrap(), Some(before));
    }

    #[test]
    fn restore_rejects_unsorted_curve_without_losing_state() {
        let ft = FreezeThaw::try_new(1).unwrap();
        let v = view(Direction::Maximize);
        let reporter = meta(9, 9);
        ft.on_report(&v, &reporter, 1, &[0.5]).unwrap();
        let before = ft.state().unwrap().unwrap();
        let mut malformed = before.clone();
        malformed.data["curves"]["9"] = serde_json::json!([[5, 0.5], [2, 0.2]]);

        assert!(matches!(
            ft.restore_state(&malformed),
            Err(crate::error::Error::Storage(_))
        ));
        assert_eq!(ft.state().unwrap(), Some(before));
    }

    #[test]
    fn restore_rejects_duplicate_curve_steps_without_losing_state() {
        let ft = FreezeThaw::try_new(1).unwrap();
        let v = view(Direction::Maximize);
        let reporter = meta(9, 9);
        ft.on_report(&v, &reporter, 1, &[0.5]).unwrap();
        let before = ft.state().unwrap().unwrap();
        let mut malformed = before.clone();
        malformed.data["curves"]["9"] = serde_json::json!([[2, 0.2], [2, 0.3]]);

        assert!(matches!(
            ft.restore_state(&malformed),
            Err(crate::error::Error::Storage(_))
        ));
        assert_eq!(ft.state().unwrap(), Some(before));
    }

    /// FIX C — the curve store is bounded: a trial's curve is evicted from the
    /// store once the view carries it (paused or finished), so a paused-but-never
    /// -thawed trial cannot accumulate its points for the life of the study.
    #[test]
    fn the_store_evicts_a_settled_trials_curve() {
        let ft = FreezeThaw::try_new(1).unwrap();
        let mut v = view(Direction::Maximize);
        // Trial id 9 streams four points into the store (it is absent from the
        // ask-time view, the stateful-scheduler premise).
        let reporter = meta(9, 9);
        for &(step, value) in &pow3_curve(0.5, 1.0, 0.8, &[1, 2, 3, 4]) {
            ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        assert!(
            !ft.curve_of(TrialId::new(9)).unwrap().is_empty(),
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
            ft.curve_of(TrialId::new(9)).unwrap().is_empty(),
            "the paused trial's curve is evicted once the view carries it"
        );
        assert!(
            !ft.curve_of(TrialId::new(10)).unwrap().is_empty(),
            "the still-active reporter's own curve is kept"
        );
    }

    /// a stale paused view cannot evict a resumed reporter's uncommitted
    /// tail from the scheduler's curve store.
    #[test]
    fn stale_paused_view_keeps_a_resumed_trials_new_curve_points() {
        let ft = FreezeThaw::try_new(1).unwrap();
        let mut stale = view(Direction::Maximize);
        let mut paused = FrozenTrial::new(TrialId::new(9), TrialNumber::new(9), STUDY, 0);
        paused.state = TrialState::Paused;
        paused.intermediates = vec![(1, vec![0.3]), (2, vec![0.45]), (3, vec![0.52])];
        stale.upsert(paused);
        ft.record_point(TrialId::new(9), 4, 0.56).unwrap();

        ft.prune_settled(&stale, TrialId::new(10)).unwrap();

        assert_eq!(ft.curve_of(TrialId::new(9)).unwrap(), [(4, 0.56)]);
    }

    /// repeated decisions with an unchanged competitor curve reuse its
    /// fit, keyed by that exact curve; a changed curve replaces the entry.
    /// The reuse is counted, because a refit stores the same entry.
    #[test]
    fn unchanged_competitor_fit_is_cached_across_reports() {
        let ft = FreezeThaw::try_new(1).unwrap();
        let competitor = pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4]);
        let mut v = view(Direction::Maximize);
        v.upsert(occupant(1, TrialState::Paused, &competitor));
        let reporter = meta(9, 9);
        // The reporter needs a modelled curve before competitors are fitted.
        for (step, value) in pow3_curve(0.8, 1.0, 0.9, &[1, 2, 3, 4]) {
            ft.on_report(&v, &reporter, step, &[value]).unwrap();
        }
        let cached = ft
            .cached_fit(TrialId::new(101))
            .expect("competitor fit cached on the first modelled report");
        assert_eq!(cached.0, competitor, "the entry is keyed by the view curve");
        assert!(cached.1.is_some(), "a clean pow-3 curve fits");
        super::policy::take_competitor_fits();

        ft.on_report(&v, &reporter, 5, &[0.8]).unwrap();
        assert_eq!(ft.cached_fit(TrialId::new(101)), Some(cached));
        assert_eq!(
            super::policy::take_competitor_fits(),
            (1, 0),
            "the unchanged competitor curve reuses its fit"
        );

        let grown = pow3_curve(0.9, 1.0, 0.95, &[1, 2, 3, 4, 5]);
        v.upsert(occupant(1, TrialState::Paused, &grown));
        ft.on_report(&v, &reporter, 6, &[0.81]).unwrap();
        assert_eq!(
            ft.cached_fit(TrialId::new(101)).map(|(curve, _)| curve),
            Some(grown),
            "a changed competitor curve is refitted"
        );
        assert_eq!(super::policy::take_competitor_fits(), (0, 1));
    }

    /// FIX C — after eviction, a **resumed** reporter's curve is still complete:
    /// [`reporter_curve`](FreezeThaw::reporter_curve) stitches its pre-pause points
    /// (which the view carries) to its post-resume points (in the store).
    #[test]
    fn a_resumed_reporters_curve_merges_view_and_store() {
        let ft = FreezeThaw::try_new(1).unwrap();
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
            ft.reporter_curve(&v, TrialId::new(9)).unwrap(),
            vec![(1, 0.30), (2, 0.45), (3, 0.52), (4, 0.56), (5, 0.70)],
            "the resumed reporter's full curve = view (pre-pause) + store (post-resume)"
        );
    }

    /// FIX B — `resume_candidates` (the slot-driven resume) offers the same best
    /// paused trial the terminal `on_trial_end` path does, so the two never
    /// disagree.
    #[test]
    fn resume_candidates_offers_the_best_paused_trial() {
        let ft = FreezeThaw::try_new(1).unwrap().with_kappa(0.0);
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
            let ft = FreezeThaw::try_new(1).unwrap();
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
        let _ = FreezeThaw::try_new(0).expect_err("zero interval must be rejected");
        FreezeThaw::try_new(1).expect("one-step interval must be accepted");
    }

    #[test]
    fn poisoned_curve_store_is_reported_by_every_stateful_path() {
        let ft = FreezeThaw::try_new(1).unwrap();
        ft.poison_store_for_test();

        let view = view(Direction::Maximize);
        let reporter = meta(9, 9);
        let poisoned = |result: crate::error::Result<()>| {
            assert!(matches!(
                result,
                Err(crate::error::Error::Scheduler(message))
                    if message == "FreezeThaw curve store mutex is poisoned"
            ));
        };

        assert!(matches!(
            ft.curve_of(TrialId::new(9)),
            Err(crate::error::Error::Scheduler(_))
        ));
        poisoned(ft.on_report(&view, &reporter, 1, &[0.5]).map(|_| ()));
        poisoned(ft.state().map(|_| ()));
        poisoned(ft.on_trial_end(&view, &completed(9, 0.5, &[])).map(|_| ()));
        let blob = StateBlob::new(
            FREEZE_THAW_BLOB_KIND,
            FREEZE_THAW_BLOB_VERSION,
            serde_json::json!({"curves": {}}),
        );
        poisoned(ft.restore_state(&blob));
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
            .scheduler(Arc::new(FreezeThaw::try_new(1).unwrap()))
            .budget(Budget::new_with_trials(4))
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
