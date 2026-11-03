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

#[cfg(doc)]
use super::{AshaPruner, MedianPruner, Scheduler};
use super::{FanReportMode, PopulationDecision, PopulationReport, PopulationReportMode};
#[cfg(doc)]
use crate::trial::FrozenTrial;
#[cfg(doc)]
use crate::view::StudyView;

mod patient;
mod wilcoxon;

pub use patient::Patient;
pub use wilcoxon::{
    DEFAULT_ALPHA, DEFAULT_MIN_PAIRS, WilcoxonPruner, WilcoxonReport, wilcoxon_signed_rank,
    wilcoxon_worse,
};

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::wilcoxon;
    use super::{Patient, WilcoxonPruner};
    use crate::direction::Direction;
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::{
        AshaPruner, Command, Decision, FanReportMode, FreezeThaw, NopScheduler, Scheduler,
        SchedulerState, ScriptedSchedulerCapability,
    };
    use crate::storage::StateBlob;
    use crate::trial::{FrozenTrial, TrialMeta, TrialState};
    use crate::view::StudyView;
    use std::sync::{Arc, Mutex};

    const STUDY: StudyId = StudyId::new(1);

    fn meta(number: u64) -> TrialMeta {
        TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), 0)
    }

    #[expect(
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
        let report = wilcoxon::wilcoxon_signed_rank(&d);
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
        let report = wilcoxon::wilcoxon_signed_rank(&[1.0, -1.0, 2.0, 2.0]);
        assert_eq!(report.pairs, 4);
        assert_eq!(report.w_minus, 1.5);
        assert_eq!(report.w_plus, 1.5 + 3.5 + 3.5);

        // Zeros and non-finite are dropped.
        let z = wilcoxon::wilcoxon_signed_rank(&[0.0, 1.0, -2.0, f64::NAN, f64::INFINITY]);
        assert_eq!(z.pairs, 2);
        assert_eq!(z.w_plus, 1.0);
        assert_eq!(z.w_minus, 2.0);

        // No differences at all -> no evidence, not a panic.
        let empty = wilcoxon::wilcoxon_signed_rank(&[0.0, 0.0]);
        assert_eq!(empty.pairs, 0);
        assert_eq!(empty.one_sided_p(true), 1.0);
    }

    /// The `p`-value itself, against 40-digit `mpmath` evaluations of
    /// `1 − Φ((W − n(n+1)/4 − ½) / σ)`, `σ² = n(n+1)(2n+1)/24 − Σ(t³ − t)/48`:
    /// both tails, the continuity correction and the tie correction.
    #[test]
    fn one_sided_p_matches_the_normal_approximation() {
        let close = |got: f64, want: f64, what: &str| {
            assert!(
                (got - want).abs() <= 1e-14,
                "{what}: got {got:.17e}, want {want:.17e}"
            );
        };
        // W⁺ = 33, W⁻ = 3, n = 8, no ties: σ² = 51.
        let d = [0.5, 0.7, -0.2, 0.9, 0.3, -0.1, 0.4, 0.8];
        let report = wilcoxon::wilcoxon_signed_rank(&d);
        close(
            report.one_sided_p(true),
            0.021_157_637_452_856_987,
            "W+ tail",
        );
        close(
            report.one_sided_p(false),
            0.985_013_013_206_722_1,
            "W- tail",
        );
        // |d| = [1, 1, 2, 2]: two tie pairs, Σ(t³ − t) = 12, σ² = 7.5 − 0.25.
        let tied = wilcoxon::wilcoxon_signed_rank(&[1.0, -1.0, 2.0, 2.0]);
        close(tied.one_sided_p(true), 0.132_602_696_295_753_8, "tied W+");
        close(tied.one_sided_p(false), 0.931_302_587_072_099_6, "tied W-");
    }

    /// The paired decision: the same data yields opposite verdicts under the two
    /// directions, and a null sample never prunes.
    #[test]
    fn wilcoxon_worse_is_direction_aware() {
        // Candidate is larger than incumbent on 6 of 8 pairs (see the statistic
        // test): worse for minimize, better for maximize.
        let incumbent = [0.0; 8];
        let candidate = [0.5, 0.7, -0.2, 0.9, 0.3, -0.1, 0.4, 0.8];
        assert!(
            wilcoxon::wilcoxon_worse(&candidate, &incumbent, Direction::Minimize, 0.05, 5).unwrap()
        );
        assert!(
            !wilcoxon::wilcoxon_worse(&candidate, &incumbent, Direction::Maximize, 0.05, 5)
                .unwrap()
        );

        // Identical samples: no difference, never worse.
        assert!(
            !wilcoxon::wilcoxon_worse(&candidate, &candidate, Direction::Minimize, 0.05, 5)
                .unwrap()
        );
        // Too few pairs: not enough evidence.
        assert!(
            !wilcoxon::wilcoxon_worse(&[1.0, 2.0], &[0.0, 0.0], Direction::Minimize, 0.05, 5)
                .unwrap()
        );
    }

    /// The free function holds the same `0 < alpha < 1` contract as the
    /// pruner: a level outside the open interval (or `NaN`) is an error, even
    /// when there are too few pairs to test, rather than "never worse" (`NaN`)
    /// or "always worse" (`alpha > 1`).
    #[test]
    fn wilcoxon_worse_rejects_an_alpha_outside_the_open_unit_interval() {
        let incumbent = [0.0; 8];
        let candidate = [0.5, 0.7, -0.2, 0.9, 0.3, -0.1, 0.4, 0.8];
        for alpha in [
            0.0,
            1.0,
            -0.1,
            1.1,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            for pairs in [&candidate[..], &candidate[..2]] {
                let Err(Error::InvalidSpace(message)) =
                    wilcoxon::wilcoxon_worse(pairs, &incumbent, Direction::Minimize, alpha, 5)
                else {
                    panic!("alpha {alpha:?} must be rejected");
                };
                assert!(message.contains("alpha"), "{message}");
            }
        }
        assert!(
            wilcoxon::wilcoxon_worse(&candidate, &incumbent, Direction::Minimize, 0.5, 5).unwrap()
        );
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
        ) -> Result<Decision> {
            self.record("on_report");
            Ok(Decision::Pause)
        }

        fn on_trial_end(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<Vec<Command>> {
            self.record("on_trial_end");
            Ok(vec![Command::ResumeTrial(TrialId::new(91))])
        }

        fn resume_candidates(&self, _study: &StudyView) -> Result<Vec<Command>> {
            self.record("resume_candidates");
            Ok(vec![Command::ResumeTrial(TrialId::new(92))])
        }

        fn state(&self) -> Result<Option<SchedulerState>> {
            self.record("state");
            Ok(Some(StateBlob::new(
                "stateful-spy",
                1,
                serde_json::json!({"restored": true}),
            )))
        }

        fn restore_state(&self, _blob: &SchedulerState) -> Result<()> {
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

    /// The significance level is validated when the pruner is built: the open
    /// interval `(0, 1)` is accepted, its endpoints, anything outside it and
    /// `NaN` are refused, so a constructed pruner can never hold an alpha that
    /// would fail (or silently misbehave) at report time.
    #[test]
    fn wilcoxon_pruner_rejects_invalid_alpha_at_construction() {
        for alpha in [
            0.0,
            1.0,
            -0.1,
            1.1,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            let Err(Error::InvalidSpace(message)) = WilcoxonPruner::new().with_alpha(alpha) else {
                panic!("alpha {alpha:?} must be rejected");
            };
            assert!(message.contains("alpha"), "{message}");
        }

        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for alpha in [0.05, 0.5] {
            let pruner = WilcoxonPruner::new().with_alpha(alpha).unwrap();
            assert_eq!(
                pruner.on_report(&view, &meta(0), 1, &[0.5]).unwrap(),
                Decision::Continue,
                "alpha {alpha} is accepted"
            );
        }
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
            ) -> Result<Decision> {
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
            ) -> Result<Decision> {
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
        let patient = Patient::new(0, Arc::<StatefulSpy>::clone(&spy));
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let meta = meta(0);
        assert_eq!(
            patient.fan_report_mode(),
            FanReportMode::AlignedAggregate,
            "the decorator preserves the inner fan-report contract"
        );
        assert_eq!(
            Patient::new(0, Arc::new(super::super::pbt::Pbt::try_new(1).unwrap()))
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
        let patient = Patient::new(0, Arc::new(FreezeThaw::try_new(1).unwrap()));
        for (step, value) in [(1, 0.30), (2, 0.45), (3, 0.52)] {
            patient.on_report(&view, &reporter, step, &[value]).unwrap();
        }
        let blob = patient.state().unwrap().expect("the curve store has state");

        let restored = Patient::new(0, Arc::new(FreezeThaw::try_new(1).unwrap()));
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
            ) -> Result<Decision> {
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
            Err(Error::OutOfRange { param, .. }) if param == "objective"
        ));
    }

    /// Patient composes over a real pruner: it suppresses an ASHA prune that
    /// would otherwise fire immediately at a rung.
    #[test]
    fn patient_composes_over_asha() {
        let asha = AshaPruner::try_new(1, 27, 3).unwrap();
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
        let patient = Patient::new(2, Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()));
        assert_eq!(
            patient.on_report(&view, &trial, 1, &[99.0]).unwrap(),
            Decision::Continue
        );
    }
}
