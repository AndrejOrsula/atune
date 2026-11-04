//! The scheduler seam: how a running trial's fate is decided.
//!
//! A scheduler is a **superset of a pruner**. Conflating the two — as Optuna
//! does — makes pause, resume and fork inexpressible, which rules out the
//! entire PBT/PASHA family ([the
//! scheduler](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/)). Here a pruner is
//! simply a scheduler that only ever answers [`Decision::Continue`] or
//! [`Decision::Prune`].
//!
//! Two shapes are load-bearing:
//!
//! - [`Scheduler::on_report`] takes a **slice** of values, because pruning is
//!   multi-objective-aware from day one (an acknowledged gap in prior art);
//! - `step` is counted in the study's declared
//!   [`ResourceUnit`](crate::study::ResourceUnit), so multi-fidelity
//!   arithmetic is explicit rather than "whatever `step` meant to the caller".
//!
//! # The built-in schedulers
//!
//! | Scheduler | Kind | Acts when |
//! |---|---|---|
//! | [`NopScheduler`] | none | never — the default |
//! | [`MedianPruner`] | pruner | worse than the percentile of the completed trials at the same step (variance-aware variant available) |
//! | [`AshaPruner`] | pruner | not in the top `1/η` of the trials that reached a rung |
//! | [`HyperbandPruner`] | pruner | as ASHA, within a `crc32(study, trial)`-assigned bracket |
//! | [`FreezeThaw`] | scheduler | pauses underperformers by extrapolated learning-curve asymptotes and resumes promising paused trials when a slot opens |
//! | [`Patient`] | decorator | delays an inner prune until `N` non-improving reports |
//! | [`WilcoxonPruner`] | pruner | significantly worse than the incumbent under a paired signed-rank test |
//! | [`Pbt`] | scheduler | forks an underperformer from a top performer at each interval (exploit + explore) |
//!
//! [`Pbt`] is the first scheduler that uses [`Decision::Fork`] rights — a
//! population of trials in which an underperformer copies and perturbs a top
//! performer's checkpoint (the guide's [population-based
//! training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/) walks it end to end).
//!
//! ASHA and Hyperband share a reusable rung core — the [`RungLadder`] of
//! resource levels, the [`is_promotable`] promotion rule, and the storage-free
//! [`bracket_of`] bracket assignment — which DEHB reuses unchanged.
//!
//! # Determinism honesty
//!
//! Every real scheduler here decides from the ask-time
//! [`crate::study::StudyView`] — median/percentile against the trials
//! completed by then, ASHA/Hyperband against whichever trials had filled a rung.
//! That set is **completion-order dependent under parallelism**, so a scheduled
//! study is *replayable* (its recorded history explains every prune) rather than
//! *pre-determined* (computable from the seed before it runs) — exactly the
//! standing of a history-dependent sampler ([determinism,
//! honestly](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/)).
//! Under a single worker with a fixed seed the completion order is fixed, so the
//! pruning is fully reproducible. Each scheduler restates this in its own docs.

mod api;
mod asha;
mod forwarding;
mod freeze_thaw;
mod hyperband;
mod median;
mod nop;
mod pbt;
mod population;
mod rung;
mod wrappers;

pub use api::{
    Command, Decision, FanReportMode, PopulationDecision, PopulationReport, PopulationReportMode,
    Scheduler, SchedulerState,
};
// Defined beside the `StudyConfig` that records them; this module
// stays their public path. `RestartMode` lives there so storage's outbox can
// name it without importing `scheduler`.
pub use crate::study_data::{RestartMode, ScriptedSchedulerCapability};
pub use asha::{AshaPruner, DEFAULT_REDUCTION_FACTOR};
pub use freeze_thaw::{
    DEFAULT_FREEZE_FACTOR, DEFAULT_KAPPA, DEFAULT_MIN_POINTS, FREEZE_THAW_BLOB_KIND,
    FREEZE_THAW_BLOB_VERSION, FreezeThaw, MIN_ALPHA, Pow3Fit, REMAINING_FACTOR, fit_pow3,
};
pub use hyperband::HyperbandPruner;
pub use median::{Dispersion, MedianPruner};
pub use nop::NopScheduler;
pub use pbt::{
    DEFAULT_BOTTOM_FRACTION, DEFAULT_PERTURB_DOWN, DEFAULT_PERTURB_UP, DEFAULT_TOP_FRACTION, Pbt,
    Perturb, TieBreak,
};
pub use population::population_view;
pub use rung::{
    MIN_REDUCTION_FACTOR, RungLadder, RungOccupancy, RungTable, bracket_of, crc32_ieee,
    is_promotable,
};
// The scheduler helpers PBT and the facade's PB2 share, following
// `atune_core::special`: one copy, so their populations and quantiles
// agree bit for bit. Hidden because it is a cross-crate seam, not supported API.
#[doc(hidden)]
pub mod shared {
    //! Scheduler helpers shared with the facade's PB2; not supported API.
    pub use super::pbt::quantile_count;
    pub use super::rung::{occupies_population, value_at_step};
}
pub use wrappers::{
    DEFAULT_ALPHA, DEFAULT_MIN_PAIRS, Patient, WilcoxonPruner, WilcoxonReport,
    wilcoxon_signed_rank, wilcoxon_worse,
};

#[cfg(test)]
mod tests {
    use super::{
        AshaPruner, Command, Decision, FanReportMode, FreezeThaw, HyperbandPruner, MedianPruner,
        NopScheduler, Patient, Pbt, PopulationReport, PopulationReportMode, RestartMode, Scheduler,
        WilcoxonPruner,
    };
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId};
    use crate::space::Assignment;
    use crate::trial::{FrozenTrial, TrialMeta};
    use crate::view::StudyView;

    /// Proves the seam is implementable with only `on_report`.
    #[derive(Debug)]
    struct AlwaysContinue;

    impl Scheduler for AlwaysContinue {
        fn on_report(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _step: u64,
            _values: &[f64],
        ) -> Result<Decision> {
            Ok(Decision::Continue)
        }
    }

    #[test]
    fn population_view_finds_members_by_number_and_keeps_identity_errors() {
        use crate::id::TrialNumber;
        use crate::trial::TrialState;
        let study = StudyId::new(0);
        let mut view = StudyView::new(study, vec![crate::study::Direction::Minimize], None);
        for n in 0..3_u64 {
            let mut trial = FrozenTrial::new(TrialId::new(10 + n), TrialNumber::new(n), study, 0);
            trial.state = TrialState::Running;
            view.upsert(trial);
        }
        let report = |id, number| {
            PopulationReport::new(
                TrialMeta::new(TrialId::new(id), TrialNumber::new(number), 0),
                4,
                vec![0.5],
            )
        };

        let merged = super::population_view(&view, &[report(11, 1)]).unwrap();
        assert_eq!(
            merged.get(TrialNumber::new(1)).unwrap().intermediates,
            vec![(4, vec![0.5])]
        );
        // A known id under another member's number is an identity conflict.
        assert!(matches!(
            super::population_view(&view, &[report(11, 2)]),
            Err(Error::Conflict(message)) if message.contains("identity does not match")
        ));
        // An unknown id is absent, even when its number names a member.
        assert!(matches!(
            super::population_view(&view, &[report(99, 1)]),
            Err(Error::NotFound(message)) if message.contains("absent from the study view")
        ));
    }

    #[test]
    fn the_seam_is_object_safe_and_defaults_are_inert() {
        let scheduler: std::sync::Arc<dyn Scheduler> = std::sync::Arc::new(AlwaysContinue);
        assert_eq!(scheduler.fan_report_mode(), FanReportMode::Unsupported);
        assert_eq!(
            scheduler.population_report_mode(),
            PopulationReportMode::Unsupported
        );
        let view = StudyView::new(StudyId::new(0), vec![], None);
        let meta = TrialMeta::new(TrialId::new(1), crate::id::TrialNumber::new(0), 0);
        assert_eq!(
            scheduler.on_report(&view, &meta, 1, &[0.5, 0.25]).unwrap(),
            Decision::Continue
        );
        assert!(matches!(
            scheduler
                .on_population_report(&view, &[PopulationReport::new(meta, 1, vec![0.5, 0.25])]),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(
            scheduler
                .on_trial_end(
                    &view,
                    &FrozenTrial::new(
                        TrialId::new(1),
                        crate::id::TrialNumber::new(0),
                        StudyId::new(0),
                        0
                    )
                )
                .unwrap(),
            [] as [Command; 0]
        );
        assert!(scheduler.state().unwrap().is_none());
        // The default `resume_candidates` is inert: a scheduler that never pauses
        // offers no slot-driven resume, so the loop's fresh-trial path is
        // unchanged (ASHA/Median/Hyperband/PBT/Nop all inherit this).
        assert_eq!(
            scheduler.resume_candidates(&view).unwrap(),
            [] as [Command; 0]
        );
        // A stateless scheduler must not silently accept state from another
        // algorithm, which would make a scheduler switch look like a resume.
        assert!(matches!(
            scheduler.restore_state(&crate::storage::StateBlob::new(
                "another-scheduler",
                1,
                serde_json::json!({}),
            )),
            Err(Error::Incompatible { .. })
        ));
    }

    #[test]
    fn nop_scheduler_rejects_foreign_state() {
        let scheduler = NopScheduler::new();
        assert!(scheduler.state().unwrap().is_none());
        assert!(matches!(
            scheduler.restore_state(&crate::storage::StateBlob::new(
                "stateful-scheduler",
                1,
                serde_json::json!({ "generation": 3 }),
            )),
            Err(Error::Incompatible { .. })
        ));
    }

    #[test]
    fn every_core_builtin_declares_aligned_fan_reports() {
        let schedulers: Vec<Box<dyn Scheduler>> = vec![
            Box::new(NopScheduler::new()),
            Box::new(MedianPruner::new()),
            Box::new(AshaPruner::try_new(1, 9, 3).unwrap()),
            Box::new(HyperbandPruner::try_new(1, 9, 3).unwrap()),
            Box::new(WilcoxonPruner::new()),
            Box::new(Pbt::try_new(1).unwrap()),
            Box::new(FreezeThaw::try_new(1).unwrap()),
            Box::new(Patient::new(1, std::sync::Arc::new(NopScheduler::new()))),
        ];
        for scheduler in schedulers {
            assert_eq!(scheduler.fan_report_mode(), FanReportMode::AlignedAggregate);
        }
    }

    #[test]
    fn restart_modes_validate_their_parameters() {
        RestartMode::Fresh
            .validate()
            .expect("fresh restart mode is valid");
        assert!(!RestartMode::Fresh.inherits_checkpoint());
        let mode = RestartMode::try_new_with_shrink_perturb(1.0, 0.0).unwrap();
        assert!(mode.inherits_checkpoint());
        assert_eq!(mode.name(), "shrink_perturb");
        assert_eq!(RestartMode::Fresh.name(), "fresh");
        for (shrink, noise) in [
            (0.0, 0.1),
            (1.5, 0.1),
            (-0.1, 0.1),
            (f64::NAN, 0.1),
            (0.5, -0.1),
            (0.5, f64::INFINITY),
            (0.5, f64::NAN),
        ] {
            assert!(
                matches!(
                    RestartMode::try_new_with_shrink_perturb(shrink, noise),
                    Err(Error::Scheduler(_))
                ),
                "({shrink}, {noise}) must be rejected"
            );
        }
        assert_eq!(
            serde_json::to_string(&RestartMode::Fresh).unwrap(),
            "\"fresh\""
        );
        assert_eq!(
            serde_json::to_string(&mode).unwrap(),
            r#"{"shrink_perturb":{"shrink":1.0,"noise":0.0}}"#
        );
    }

    #[test]
    fn decisions_classify_correctly_and_round_trip() {
        assert!(!Decision::Continue.stops_the_trial());
        assert!(Decision::Prune.stops_the_trial());
        assert!(Decision::Pause.stops_the_trial());

        let fork = Decision::Fork {
            parent: TrialId::new(3),
            mutation: Assignment::new(),
        };
        assert!(!fork.stops_the_trial(), "a fork does not stop the parent");

        let restart = Decision::Restart {
            parent: TrialId::new(3),
            mutation: Assignment::new(),
            mode: RestartMode::try_new_with_shrink_perturb(0.4, 0.01).unwrap(),
        };
        assert!(
            !restart.stops_the_trial(),
            "a restart does not stop the parent"
        );

        for decision in [
            Decision::Continue,
            Decision::Prune,
            Decision::Pause,
            fork,
            restart,
        ] {
            let json = serde_json::to_string(&decision).unwrap();
            assert_eq!(serde_json::from_str::<Decision>(&json).unwrap(), decision);
        }
        let command = Command::ResumeTrial(TrialId::new(9));
        let json = serde_json::to_string(&command).unwrap();
        assert_eq!(serde_json::from_str::<Command>(&json).unwrap(), command);
    }
}
