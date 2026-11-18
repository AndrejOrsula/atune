use super::{
    AshaPruner, Command, Decision, FanReportMode, FreezeThaw, HyperbandPruner, MedianPruner,
    NopScheduler, Patient, Pbt, PopulationReport, PopulationReportMode, RestartMode, Scheduler,
    WilcoxonPruner,
};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::space::Assignment;
use crate::storage::StateBlob;
use crate::study::Direction;
use crate::trial::{FrozenTrial, Intermediate, TrialMeta};
use crate::view::StudyView;
use std::sync::Arc;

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

/// A pow-3 curve `y(t) = c − a·t^(−α)` sampled at `steps`.
#[expect(
    clippy::cast_precision_loss,
    reason = "test curves use small integer steps as exact floating-point exponents"
)]
pub(super) fn pow3_curve(a: f64, alpha: f64, c: f64, steps: &[u64]) -> Vec<(u64, f64)> {
    steps
        .iter()
        .map(|&step| (step, c - a * (step as f64).powf(-alpha)))
        .collect()
}

#[test]
fn population_view_finds_members_by_number_and_keeps_identity_errors() {
    use crate::id::TrialNumber;
    use crate::trial::TrialState;
    let study = StudyId::new(0);
    let mut view = StudyView::new(study, vec![Direction::Minimize], None);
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
        vec![Intermediate {
            step: 4,
            values: vec![0.5]
        }]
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
    let scheduler: Arc<dyn Scheduler> = Arc::new(AlwaysContinue);
    assert_eq!(scheduler.fan_report_mode(), FanReportMode::Unsupported);
    assert_eq!(
        scheduler.population_report_mode(),
        PopulationReportMode::Unsupported
    );
    let view = StudyView::new(StudyId::new(0), vec![], None);
    let meta = TrialMeta::new(TrialId::new(1), TrialNumber::new(0), 0);
    assert_eq!(
        scheduler.on_report(&view, &meta, 1, &[0.5, 0.25]).unwrap(),
        Decision::Continue
    );
    assert!(matches!(
        scheduler.on_population_report(&view, &[PopulationReport::new(meta, 1, vec![0.5, 0.25])]),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(
        scheduler
            .on_trial_end(
                &view,
                &FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0)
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
        scheduler.restore_state(&StateBlob::new(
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
        scheduler.restore_state(&StateBlob::new(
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
        Box::new(Patient::new(1, Arc::new(NopScheduler::new()))),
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
