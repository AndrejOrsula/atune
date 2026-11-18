//! The chart's observation folds each revision in and stays the observation
//! of the controller's latest snapshot.

use atune_gui::StudyObservation;

use super::{Pace, Session};
use crate::controller::{Controller, RunConfig, SamplerChoice, SchedulerChoice, TrialOrigin};
use crate::problem::Problem;
use egui::{FullOutput, RawInput, Shape, Theme};

/// The observation a fresh session would build of `session`'s controller now.
fn rebuilt(session: &Session) -> Option<StudyObservation> {
    let config = session.controller.config();
    session.controller.snapshot().map(|snapshot| {
        StudyObservation::new(
            config.problem.name().to_owned(),
            format!(
                "{} · {} · seed {}",
                config.sampler.label(),
                config.scheduler.label(),
                config.seed
            ),
            snapshot,
        )
    })
}

/// Runs `config` to its end, refreshing after one, two or three ticks in
/// turn so a refresh folds several revisions at once, and checks the session's
/// observation after each refresh. Returns how many resumed trials it folded.
fn check(config: RunConfig) -> usize {
    let mut session = Session::new(Controller::try_new(config).unwrap(), Pace::Max, false);
    session.refresh_observation();
    assert!(session.observation.is_none(), "nothing to observe yet");
    session.controller.start();
    let mut ticks = 0;
    while !session.controller.is_finished() {
        for _ in 0..=ticks % 3 {
            session.controller.tick();
        }
        ticks += 1;
        session.refresh_observation();
        let observed = session
            .observation
            .as_ref()
            .map(|observed| &observed.observation);
        assert_eq!(
            observed,
            rebuilt(&session).as_ref(),
            "{}",
            session.controller.config().key()
        );
    }
    session
        .controller
        .records()
        .iter()
        .filter(|record| record.origin == TrialOrigin::Resume)
        .count()
}

/// Every sampler and scheduler the page offers, forks, prunes, pauses and the
/// two-objective CARBS study included.
#[test]
fn each_revision_folds_into_the_observation_of_the_latest_snapshot() {
    for sampler in SamplerChoice::ALL {
        for scheduler in SchedulerChoice::ALL {
            check(RunConfig::new_with_demo(Problem::Rastrigin, sampler, scheduler).with_budget(24));
        }
    }
    let resumed: usize = SamplerChoice::ALL
        .into_iter()
        .map(|sampler| {
            check(RunConfig::new_with_demo(
                Problem::Rastrigin,
                sampler,
                SchedulerChoice::FreezeThaw,
            ))
        })
        .sum();
    assert!(resumed > 0, "some run resumes a paused trial");
}

/// A reset observes the next run from its own snapshot, even once it has
/// more records than the old run's observation folded in.
#[test]
fn a_reset_observes_the_new_run_from_scratch() {
    let config = RunConfig::new_with_demo(
        Problem::Rastrigin,
        SamplerChoice::Random,
        SchedulerChoice::None,
    );
    let mut session = Session::new(Controller::try_new(config).unwrap(), Pace::Max, false);
    session.controller.start();
    for _ in 0..2 {
        session.controller.tick();
    }
    session.refresh_observation();
    let observed = |session: &Session| {
        session
            .observation
            .as_ref()
            .map(|observed| observed.observation.view().len())
    };
    assert_eq!(observed(&session), Some(2));

    session.controller.reset().unwrap();
    session.controller.start();
    for _ in 0..5 {
        session.controller.tick();
    }
    session.refresh_observation();
    assert_eq!(observed(&session), Some(5));
    assert_eq!(
        session
            .observation
            .as_ref()
            .map(|observed| &observed.observation),
        rebuilt(&session).as_ref()
    );

    session.controller.reset().unwrap();
    session.refresh_observation();
    assert_eq!(observed(&session), None, "the new run has no snapshot yet");
}

/// Each filled circle the chart panel paints, as its radius and whether it
/// lies inside `area`.
fn circles(output: &FullOutput, area: egui::Rect) -> Vec<(f32, bool)> {
    output
        .shapes
        .iter()
        .filter_map(|clipped| match &clipped.shape {
            Shape::Circle(circle) => Some((circle.radius, area.contains(circle.center))),
            _ => None,
        })
        .collect()
}

/// The values chart paints the session's observation with the viewer's own
/// charts: one marker per point of the incumbent curve under the best-so-far
/// line for a single objective, and for CARBS's value and cost every visible
/// trial with the Pareto front highlighted, all inside the panel.
#[test]
fn the_values_chart_paints_the_observed_study() {
    for sampler in [SamplerChoice::Random, SamplerChoice::Carbs] {
        let config = RunConfig::new_with_demo(Problem::Rastrigin, sampler, SchedulerChoice::None)
            .with_budget(24);
        let mut session = Session::new(Controller::try_new(config).unwrap(), Pace::Max, false);
        session.controller.start();
        while session.controller.tick() {}
        session.refresh_observation();
        let view = session
            .observation
            .as_ref()
            .map(|observed| observed.observation.view().clone())
            .unwrap();

        let ctx = egui::Context::default();
        let area = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(480.0, 320.0));
        let output = crate::run_headless(&ctx, RawInput::default(), |ui| {
            let shown = session.show_chart(ui, area, super::session::palette(Theme::Dark));
            assert_eq!(shown, Some(area));
        });
        let circles = circles(&output, area);
        assert!(circles.iter().all(|&(_, inside)| inside), "{sampler:?}");
        let count = |radius: f32| {
            circles
                .iter()
                .filter(|&&(r, _)| (r - radius).abs() < f32::EPSILON)
                .count()
        };
        let lines = output
            .shapes
            .iter()
            .filter(|clipped| matches!(clipped.shape, Shape::Path(_)))
            .count();
        if sampler.has_cost() {
            let front = view.pareto_front().len();
            assert!(front > 0);
            assert_eq!(count(4.5), front);
            assert_eq!(count(3.5), view.visible().count());
            assert_eq!(lines, usize::from(front >= 2));
        } else {
            let markers = view.incumbent_curve().len();
            assert!(markers > 10);
            assert_eq!(count(3.5), markers);
            assert_eq!(count(4.5), 0);
            assert_eq!(lines, 1, "the best-so-far line");
        }
    }
}
