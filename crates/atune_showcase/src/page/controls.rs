//! User input, session changes, and the notices those changes produce.

use std::sync::Arc;

use super::query;
use crate::app::{Pace, Session};
use crate::belief::ModelMap;
use crate::chart::ChartKind;
use crate::controller::{
    MIN_BUDGET, PauseReason, SamplerChoice, SchedulerChoice, Status, clamp_budget,
};
use crate::landscape::{BrushSize, Landscape};
use crate::problem::Problem;

/// The exclusive upper bound for seeds drawn by the random-seed button.
const RANDOM_SEED_LIMIT: f64 = 1_000_000.0;

/// The notice for pages where the clipboard API is unavailable.
pub(crate) const NO_CLIPBOARD: &str =
    "This page cannot write to the clipboard; copy the link instead.";

/// Allows interaction only after startup and while startup has not failed.
pub(crate) fn accepts_controls(enabled: bool, startup_failed: impl FnOnce() -> bool) -> bool {
    enabled && !startup_failed()
}

/// Pauses a running controller or starts it from its current state.
pub(crate) fn toggle(session: &mut Session) {
    let controller = &mut session.controller;
    if controller.status() == &Status::Running {
        controller.pause(PauseReason::User);
    } else {
        controller.start();
    }
}

/// Pauses when the page becomes hidden and leaves resume to the user.
pub(crate) fn visibility(session: &mut Session, hidden: bool) {
    if hidden {
        session.controller.pause(PauseReason::Hidden);
    }
}

/// Uses all three selected slugs together and leaves invalid selections alone.
pub(crate) fn reconfigure(
    session: &mut Session,
    problem: &str,
    sampler: &str,
    scheduler: &str,
) -> atune::Result<()> {
    let chosen = if problem == Problem::CUSTOM_SLUG {
        Some(Problem::Custom(Arc::clone(session.custom())))
    } else {
        Problem::from_slug(problem)
    };
    let (Some(problem), Some(sampler), Some(scheduler)) = (
        chosen,
        SamplerChoice::from_slug(sampler),
        SchedulerChoice::from_slug(scheduler),
    ) else {
        return Ok(());
    };
    session.controller.reconfigure(problem, sampler, scheduler)
}

/// Applies a changed trial budget and returns the clamp or rejection notice.
pub(crate) fn budget(session: &mut Session, text: &str) -> (atune::Result<()>, Option<String>) {
    let current = session.controller.config().clone();
    match text.trim().parse::<u64>() {
        Ok(trials) => {
            let clamped = clamp_budget(trials);
            let result = if clamped == current.budget {
                Ok(())
            } else {
                session.controller.apply(current.with_budget(trials))
            };
            let notice = (clamped != trials).then(|| {
                format!("A run takes at least {MIN_BUDGET} trials, so {trials} became {clamped}.")
            });
            (result, notice)
        }
        Err(_) => (
            Ok(()),
            Some(format!("{text:?} was not used: {}", query::budget_rule())),
        ),
    }
}

/// Applies a changed seed and returns the rejection notice, if any.
pub(crate) fn seed(session: &mut Session, text: &str) -> (atune::Result<()>, Option<String>) {
    let current = session.controller.config().clone();
    match query::parse_seed(text) {
        Some(seed) if seed != current.seed => {
            (session.controller.apply(current.with_seed(seed)), None)
        }
        Some(_) => (Ok(()), None),
        None => (
            Ok(()),
            Some(format!("{text:?} was not used: {}", query::seed_rule())),
        ),
    }
}

/// Restarts with a seed drawn from a browser random value in `[0, 1)`.
pub(crate) fn random_seed(session: &mut Session, draw: f64) -> atune::Result<()> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Math.random() is in [0, 1), so the floored product is below the limit"
    )]
    let seed = (draw * RANDOM_SEED_LIMIT).floor() as u64;
    let current = session.controller.config().clone();
    session.controller.apply(current.with_seed(seed))
}

/// Changes the pace to the slider's indexed setting, if valid.
pub(crate) fn pace(session: &mut Session, value: &str) {
    if let Some(pace) = value
        .parse::<usize>()
        .ok()
        .and_then(|index| Pace::ALL.get(index))
    {
        session.pace = *pace;
    }
}

/// Changes the model map if the select's value is recognized.
pub(crate) fn map(session: &mut Session, value: &str) {
    if let Some(map) = ModelMap::from_slug(value) {
        session.view.map = map;
    }
}

/// Changes the chart if the select's value is recognized.
pub(crate) fn chart(session: &mut Session, value: &str) {
    if let Some(chart) = ChartKind::from_slug(value) {
        session.view.chart = chart;
    }
}

/// Changes the brush size if the select's value is recognized.
pub(crate) fn size(session: &mut Session, value: &str) {
    if let Some(size) = BrushSize::from_slug(value) {
        session.brush.size = size;
    }
}

/// Applies a valid formula and exposes a parse error through the session notice.
pub(crate) fn apply_formula(session: &mut Session, source: &str) -> atune::Result<()> {
    match Landscape::parse(source) {
        Ok(landscape) => session.set_custom(landscape),
        Err(message) => {
            session.refuse(message);
            Ok(())
        }
    }
}

/// Recognizes Ctrl+Enter or Cmd+Enter in the formula field.
pub(crate) fn formula_shortcut(
    key: &str,
    control: impl FnOnce() -> bool,
    command: impl FnOnce() -> bool,
) -> bool {
    key == "Enter" && (control() || command())
}

/// Returns the notice for the settled clipboard promise.
pub(crate) const fn clipboard_result<T, E>(written: &Result<T, E>) -> &'static str {
    match written {
        Ok(_) => "Link copied.",
        Err(_) => "The browser refused the clipboard; copy the link instead.",
    }
}

#[cfg(test)]
mod tests {
    use super::{
        accepts_controls, apply_formula, budget, chart, clipboard_result, formula_shortcut, map,
        pace, random_seed, reconfigure, seed, size, toggle, visibility,
    };
    use crate::app::{Pace, Session};
    use crate::belief::ModelMap;
    use crate::controller::{Controller, PauseReason, Status};
    use crate::page::query;

    /// Controls are inert before readiness and after startup failure.
    #[test]
    fn controls_require_readiness_without_startup_failure() {
        assert!(accepts_controls(true, || false));
        assert!(!accepts_controls(true, || true));
        assert!(!accepts_controls(false, || panic!(
            "no need to read the failure attribute"
        )));
    }

    /// Only Enter modified by Control or Command applies the formula.
    #[test]
    fn formula_shortcuts_require_enter_and_a_modifier() {
        assert!(formula_shortcut(
            "Enter",
            || true,
            || panic!("control already applies")
        ));
        assert!(formula_shortcut("Enter", || false, || true));
        assert!(!formula_shortcut("Enter", || false, || false));
        assert!(!formula_shortcut(
            "Space",
            || panic!("not Enter"),
            || panic!("not Enter")
        ));
    }

    fn session() -> Session {
        let controller = Controller::try_new(query::requested(|_| None).config).unwrap();
        Session::new(controller, Pace::Max, false)
    }

    fn notice(change: (atune::Result<()>, Option<String>)) -> Option<String> {
        change.0.unwrap();
        change.1
    }

    /// Committing a seed restarts only for a different valid number.
    #[test]
    fn seed_field_preserves_the_run_on_rejection_and_no_change() {
        let mut session = session();
        let generation = session.controller.generation();
        assert_eq!(notice(seed(&mut session, " 7 ")), None);
        assert_eq!(session.controller.config().seed, 7);
        assert_ne!(session.controller.generation(), generation);
        let generation = session.controller.generation();
        assert_eq!(notice(seed(&mut session, "7")), None);
        let rejection = notice(seed(&mut session, "-2")).unwrap();
        assert_eq!(
            rejection,
            "\"-2\" was not used: a seed is a whole number from 0 to 18446744073709551615."
        );
        assert_eq!(session.controller.config().seed, 7);
        assert_eq!(session.controller.generation(), generation);
    }

    /// A short budget explains its clamp, and invalid entries preserve the run.
    #[test]
    fn budget_field_clamps_and_reports_invalid_text() {
        let mut session = session();
        let generation = session.controller.generation();
        assert_eq!(notice(budget(&mut session, " 324 ")), None);
        assert_eq!(session.controller.config().budget, 324);
        assert_ne!(session.controller.generation(), generation);
        assert_eq!(
            notice(budget(&mut session, "1")).as_deref(),
            Some("A run takes at least 4 trials, so 1 became 4.")
        );
        assert_eq!(session.controller.config().budget, 4);
        let generation = session.controller.generation();
        assert!(notice(budget(&mut session, "1")).is_some());
        assert_eq!(notice(budget(&mut session, "4")), None);
        assert_eq!(
            notice(budget(&mut session, "9.5")).as_deref(),
            Some("\"9.5\" was not used: a run takes a whole number of trials, at least 4.")
        );
        assert_eq!(session.controller.config().budget, 4);
        assert_eq!(session.controller.generation(), generation);
    }

    /// Randomized seeds are floored and always restart, even when equal.
    #[test]
    fn random_seed_floors_and_restarts() {
        let mut session = session();
        random_seed(&mut session, 0.999_999_8).unwrap();
        assert_eq!(session.controller.config().seed, 999_999);
        random_seed(&mut session, 0.0).unwrap();
        assert_eq!(session.controller.config().seed, 0);
        let generation = session.controller.generation();
        random_seed(&mut session, 0.000_000_8).unwrap();
        assert_eq!(session.controller.config().seed, 0);
        assert_ne!(session.controller.generation(), generation);
    }

    /// Each view control accepts its own representation and preserves invalid selections.
    #[test]
    fn view_fields_keep_the_run_and_ignore_invalid_values() {
        let mut session = session();
        let generation = session.controller.generation();
        // Every target differs from the session's starting value.
        assert_ne!(session.pace, Pace::ALL[0]);
        assert_eq!(session.view.map, ModelMap::Mean);
        assert_eq!(session.view.chart.slug(), "values");
        assert_eq!(session.brush.size.slug(), "medium");
        pace(&mut session, "0");
        map(&mut session, "sd");
        chart(&mut session, "params");
        size(&mut session, "large");
        assert_eq!(session.pace, Pace::ALL[0]);
        assert_eq!(session.view.map, ModelMap::Deviation);
        assert_eq!(session.view.chart.slug(), "params");
        assert_eq!(session.brush.size.slug(), "large");
        pace(&mut session, "-1");
        pace(&mut session, "99");
        map(&mut session, "?");
        chart(&mut session, "?");
        size(&mut session, "?");
        assert_eq!(session.pace, Pace::ALL[0]);
        assert_eq!(session.view.map, ModelMap::Deviation);
        assert_eq!(session.view.chart.slug(), "params");
        assert_eq!(session.brush.size.slug(), "large");
        assert_eq!(session.controller.generation(), generation);
    }

    /// Start, Pause, Resume and hiding leave the expected controller state.
    #[test]
    fn toggle_and_visibility_preserve_pause_reasons() {
        let mut session = session();
        toggle(&mut session);
        assert_eq!(session.controller.status(), &Status::Running);
        visibility(&mut session, false);
        assert_eq!(session.controller.status(), &Status::Running);
        toggle(&mut session);
        assert_eq!(
            session.controller.status(),
            &Status::Paused(PauseReason::User)
        );
        toggle(&mut session);
        visibility(&mut session, true);
        assert_eq!(
            session.controller.status(),
            &Status::Paused(PauseReason::Hidden)
        );
    }

    /// An applied formula becomes the custom choice and invalid edits keep it intact.
    #[test]
    fn formula_and_run_selects_keep_a_valid_custom_formula() {
        let mut session = session();
        let generation = session.controller.generation();
        apply_formula(&mut session, "(").unwrap();
        assert!(session.notice().is_some());
        assert_eq!(session.controller.generation(), generation);
        apply_formula(&mut session, "x*x+y*y").unwrap();
        assert_eq!(session.custom().source(), "x*x+y*y");
        assert_eq!(session.controller.config().problem.slug(), "custom");
        assert!(session.notice().is_none());
        reconfigure(&mut session, "ackley", "random", "median").unwrap();
        let config = session.controller.config();
        assert_eq!(config.problem.slug(), "ackley");
        assert_eq!(config.sampler.slug(), "random");
        assert_eq!(config.scheduler.slug(), "median");
        reconfigure(&mut session, "ackley", "tpe", "none").unwrap();
        let config = session.controller.config();
        assert_eq!(config.sampler.slug(), "tpe");
        assert_eq!(config.scheduler.slug(), "none");
        reconfigure(&mut session, "custom", "random", "none").unwrap();
        assert_eq!(
            session.controller.config().problem.formula(),
            "f(x, y) = x*x+y*y"
        );
        let generation = session.controller.generation();
        for (problem, sampler, scheduler) in [
            ("?", "random", "none"),
            ("ackley", "?", "none"),
            ("ackley", "random", "?"),
        ] {
            reconfigure(&mut session, problem, sampler, scheduler).unwrap();
            assert_eq!(session.controller.generation(), generation);
        }
    }

    /// Clipboard resolution maps to the precise live-region sentences.
    #[test]
    fn clipboard_reports_the_result() {
        assert_eq!(
            super::NO_CLIPBOARD,
            "This page cannot write to the clipboard; copy the link instead."
        );
        assert_eq!(clipboard_result(&Ok::<(), ()>(())), "Link copied.");
        assert_eq!(
            clipboard_result(&Err::<(), ()>(())),
            "The browser refused the clipboard; copy the link instead."
        );
    }
}
