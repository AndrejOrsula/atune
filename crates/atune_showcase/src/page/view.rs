//! Readable DOM values and decisions about when to change them.

use std::ptr;

use egui::Rect;

use super::text;
use crate::app::{self, Pace, Session, View, compact};
use crate::belief::Prediction;
use crate::controller::{
    Controller, SchedulerChoice, Status, TrialOrigin, TrialOutcome, TrialRecord,
};
use crate::landscape::BrushKind;
use crate::problem::Problem;

/// Tracks the parts of the last session state copied to the page.
#[derive(Default)]
pub(crate) struct Sync {
    generation: Option<u64>,
    run: Option<(u64, u64, u64)>,
    view: Option<(u64, u64, Pace, View, Option<BrushKind>)>,
}

impl Sync {
    /// Refreshes fields only on a new run so pending typing survives other changes.
    pub(crate) fn inputs_changed(&mut self, controller: &Controller) -> bool {
        changed(&mut self.generation, Some(controller.generation()))
    }

    /// Refreshes run text and rows when the controller or edit notice changes.
    pub(crate) fn run_changed(&mut self, session: &Session) -> bool {
        let controller = &session.controller;
        changed(
            &mut self.run,
            Some((
                controller.generation(),
                controller.revision(),
                session.edits(),
            )),
        )
    }

    /// Refreshes view controls, the share link, and the canvas description.
    pub(crate) fn view_changed(&mut self, session: &Session) -> bool {
        let key = (
            session.controller.generation(),
            session.edits(),
            session.pace,
            session.view,
            session.brush.kind,
        );
        changed(&mut self.view, Some(key))
    }
}

fn changed<T: PartialEq>(previous: &mut T, next: T) -> bool {
    if *previous == next {
        return false;
    }
    *previous = next;
    true
}

/// Selects the `CartPole` parameter labels or the standard x/y headings.
pub(crate) fn columns(problem: &Problem) -> [String; 3] {
    match problem.bounds() {
        [bx, by] if problem.is_learner() => [
            format!("x: {}", bx.label),
            format!("y: {}", by.label),
            "log10 step size and noise".to_owned(),
        ],
        _ => ["x".to_owned(), "y".to_owned(), "x and y".to_owned()],
    }
}

/// Returns the toggle label and whether the button is disabled.
pub(crate) fn toggle(enabled: bool, status: &Status) -> (&'static str, bool) {
    let (label, available) = toggle_state(status);
    (label, !enabled || !available)
}

fn toggle_state(status: &Status) -> (&'static str, bool) {
    match status {
        Status::Ready => ("Start", true),
        Status::Running => ("Pause", true),
        Status::Paused(_) => ("Resume", true),
        Status::Done => ("Done", false),
        Status::Failed(_) => ("Stopped", false),
    }
}

/// Allows Step while ready or paused.
pub(crate) fn step_disabled(enabled: bool, status: &Status) -> bool {
    !enabled || !matches!(status, Status::Ready | Status::Paused(_))
}

/// Disables Reset while controls are inert or the run is already at its start.
pub(crate) fn reset_disabled(enabled: bool, status: &Status, done: usize) -> bool {
    !enabled || (status == &Status::Ready && done == 0)
}

/// Appends the formula to the note when the problem has a built-in function.
pub(crate) fn problem_note(problem: &Problem) -> String {
    if problem.landscape().is_some() || problem.is_learner() {
        problem.description().into_owned()
    } else {
        format!("{} {}.", problem.description(), problem.formula())
    }
}

/// Supplies new live-region text, leaving startup failures and repeats alone.
pub(crate) fn status_text(
    controller: &Controller,
    startup_failed: bool,
    current: impl FnOnce() -> Option<String>,
) -> Option<String> {
    if startup_failed {
        return None;
    }
    let text = text::status_sentence(controller);
    (current().as_deref() != Some(text.as_str())).then_some(text)
}

/// Reports whether a DOM text node differs, treating an absent node value as empty.
pub(crate) fn write_text(current: Option<String>, next: &str) -> bool {
    current.unwrap_or_default() != next
}

/// Reports whether an attribute needs writing.
pub(crate) fn attribute_changed(current: Option<&str>, next: &str) -> bool {
    current != Some(next)
}

/// Resolves history only after a user change, preserving the initial URL until then.
pub(crate) fn replace_history<T>(
    user_changed: bool,
    history: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if user_changed { history() } else { None }
}

/// Returns the label for the objective reference value used by the gap chip.
pub(crate) fn gap_label(problem: &Problem) -> &'static str {
    app::gap_reference(problem).0
}

/// Formats the best value and gap for the stat chips.
pub(crate) fn best_stats(best: Option<f64>, problem: &Problem) -> (String, String) {
    best.map_or_else(
        || ("—".to_owned(), "—".to_owned()),
        |value| (compact(value), compact(value - problem.optimum())),
    )
}

/// Returns the event chip's label and count, if the scheduler has one.
pub(crate) fn event_stat(
    scheduler: SchedulerChoice,
    records: &[TrialRecord],
) -> Option<(&'static str, usize)> {
    let count = |keep: fn(&TrialRecord) -> bool| records.iter().filter(|r| keep(r)).count();
    match scheduler {
        SchedulerChoice::None => None,
        SchedulerChoice::Pbt | SchedulerChoice::Pb2 => Some((
            "Forks",
            count(|r| matches!(r.origin, TrialOrigin::Fork { .. })),
        )),
        SchedulerChoice::FreezeThaw => Some((
            "Pauses",
            count(|r| matches!(r.outcome, TrialOutcome::Paused { .. })),
        )),
        _ => Some((
            "Pruned",
            count(|r| matches!(r.outcome, TrialOutcome::Pruned { .. })),
        )),
    }
}

/// Returns the first row that has not been rendered.
pub(crate) fn row_start(rendered: usize, available: usize) -> usize {
    rendered.min(available)
}

/// Finds the best row by identity, since one trial can have multiple transactions.
pub(crate) fn best_row(records: &[TrialRecord], best: Option<&TrialRecord>) -> Option<usize> {
    best.and_then(|best| records.iter().position(|record| ptr::eq(record, best)))
}

/// Tracks the generation and current best highlight of the table.
#[derive(Default)]
pub(crate) struct Rows {
    generation: u64,
    best: Option<usize>,
}

/// Identifies the table highlights to remove and add, in that order.
#[derive(Debug, PartialEq)]
pub(crate) struct Highlight {
    pub(crate) remove: Option<usize>,
    pub(crate) add: Option<usize>,
}

impl Rows {
    /// Clears the highlight when a new generation replaces the whole table.
    pub(crate) fn reset(&mut self, generation: u64) -> bool {
        if changed(&mut self.generation, generation) {
            self.best = None;
            true
        } else {
            false
        }
    }

    /// Returns a highlight update only if the best row has changed.
    pub(crate) fn highlight(&mut self, best: Option<usize>) -> Option<Highlight> {
        let old = self.best;
        changed(&mut self.best, best).then_some(Highlight {
            remove: old,
            add: best,
        })
    }
}

/// The formula panel, its pending field write, and its validation feedback.
pub(crate) struct Custom<'a> {
    pub(crate) visible: bool,
    pub(crate) write: Option<&'a str>,
    pub(crate) notice: &'a str,
    pub(crate) invalid: &'static str,
}

/// Updates the field only when the custom source changes.
pub(crate) fn custom<'a>(session: &'a Session, written: Option<&str>) -> Custom<'a> {
    let source = session.custom().source();
    let notice = session.notice().unwrap_or_default();
    Custom {
        visible: session.controller.config().problem.landscape().is_some(),
        write: (written != Some(source)).then_some(source),
        notice,
        invalid: if notice.is_empty() { "false" } else { "true" },
    }
}

/// Exposes the run's configuration, progress and identity on the page root.
pub(crate) fn run_attributes(controller: &Controller) -> [(&'static str, String); 11] {
    let config = controller.config();
    [
        ("data-state", controller.status().slug().to_owned()),
        ("data-run", config.key()),
        ("data-function", config.problem.slug().to_owned()),
        ("data-sampler", config.sampler.slug().to_owned()),
        ("data-scheduler", config.scheduler.slug().to_owned()),
        ("data-seed", config.seed.to_string()),
        ("data-budget", config.budget.to_string()),
        ("data-trials", controller.records().len().to_string()),
        ("data-generation", controller.generation().to_string()),
        (
            "data-digest",
            format!("{:016x}", controller.sequence_digest()),
        ),
        (
            "data-best",
            controller
                .best()
                .map_or_else(String::new, |best| format!("{:?}", best.value)),
        ),
    ]
}

/// Exposes the last painted geometry and model and landscape progress.
pub(crate) fn painted_attributes(session: &Session) -> [(&'static str, String); 9] {
    let painted = session.painted();
    [
        ("data-plot", rect_text(painted.function)),
        ("data-model-plot", rect_text(painted.model)),
        ("data-chart-plot", rect_text(painted.chart)),
        ("data-policy-plot", rect_text(painted.policy)),
        (
            "data-landscape-ms",
            milliseconds(session.landscape_seconds()),
        ),
        (
            "data-landscape",
            landscape_progress(session.landscape_progress()),
        ),
        (
            "data-model-points",
            session
                .model_points()
                .map_or_else(String::new, |points| points.to_string()),
        ),
        ("data-model-source", session.model_source().to_owned()),
        ("data-model-hover", model_hover(session.model_reading())),
    ]
}

/// Finds the slider position for a pace.
pub(crate) fn pace_index(pace: Pace) -> Option<usize> {
    Pace::ALL.iter().position(|candidate| *candidate == pace)
}

/// Formats a painted plot's left, top, width, and height.
fn rect_text(rect: Option<Rect>) -> String {
    rect.map_or_else(String::new, |r| {
        format!(
            "{:.1},{:.1},{:.1},{:.1}",
            r.left(),
            r.top(),
            r.width(),
            r.height()
        )
    })
}

/// Formats elapsed seconds as the page's landscape milliseconds.
fn milliseconds(seconds: Option<f64>) -> String {
    seconds.map_or_else(String::new, |seconds| format!("{:.0}", seconds * 1000.0))
}

/// Formats landscape progress, or marks the landscape ready.
fn landscape_progress(progress: Option<(usize, usize)>) -> String {
    progress.map_or_else(
        || "ready".to_owned(),
        |(done, total)| format!("{done}/{total}"),
    )
}

/// Formats the model tooltip's last painted reading to round-trip its bits.
fn model_hover(reading: Option<Prediction>) -> String {
    reading.map_or_else(String::new, |prediction| {
        format!("{:?} {:?}", prediction.mean, prediction.deviation)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use egui::{Pos2, RawInput, Rect, Vec2};

    use super::{
        Highlight, Rows, Sync, attribute_changed, best_row, best_stats, columns, custom,
        event_stat, gap_label, landscape_progress, milliseconds, model_hover, pace_index,
        problem_note, rect_text, replace_history, reset_disabled, row_start, status_text,
        step_disabled, toggle, write_text,
    };
    use crate::app::{Pace, Session};
    use crate::belief::Prediction;
    use crate::controller::{
        Controller, PauseReason, RunConfig, SamplerChoice, SchedulerChoice, Status, TrialOrigin,
        TrialOutcome, TrialRecord,
    };
    use crate::landscape::{BrushKind, Landscape};
    use crate::model_job::{ModelReply, ModelRequest, ModelService};
    use crate::problem::Problem;

    fn session(problem: Problem) -> Session {
        let config =
            RunConfig::new_with_demo(problem, SamplerChoice::Random, SchedulerChoice::None);
        Session::new(Controller::try_new(config).unwrap(), Pace::Max, false)
    }

    /// Configuration, run, and view updates each watch the relevant session changes.
    #[test]
    fn synchronizes_only_the_changed_parts() {
        let mut sync = Sync::default();
        let mut session = session(Problem::Ackley);
        assert!(sync.inputs_changed(&session.controller));
        assert!(sync.run_changed(&session));
        assert!(sync.view_changed(&session));
        assert!(!sync.inputs_changed(&session.controller));
        assert!(!sync.run_changed(&session));
        assert!(!sync.view_changed(&session));
        session.controller.start();
        assert!(!sync.inputs_changed(&session.controller));
        assert!(sync.run_changed(&session));
        assert!(!sync.view_changed(&session));
        session.pace = Pace::Slow;
        assert!(sync.view_changed(&session));
        assert!(!sync.run_changed(&session));
        session.brush.kind = Some(BrushKind::Hill);
        assert!(sync.view_changed(&session));
        session.view.contours = !session.view.contours;
        assert!(sync.view_changed(&session));
        session.refuse("bad edit".to_owned());
        assert!(sync.run_changed(&session));
        assert!(sync.view_changed(&session));
        session.controller.reset().unwrap();
        assert!(sync.inputs_changed(&session.controller));
        assert!(sync.run_changed(&session));
        assert!(sync.view_changed(&session));
    }

    /// The primary controls follow lifecycle, trial count, and readiness.
    #[test]
    fn buttons_cover_every_run_state() {
        for (status, label, can_toggle, can_step) in [
            (Status::Ready, "Start", true, true),
            (Status::Running, "Pause", true, false),
            (Status::Paused(PauseReason::Hidden), "Resume", true, true),
            (Status::Done, "Done", false, false),
            (Status::Failed("test".into()), "Stopped", false, false),
        ] {
            assert_eq!(toggle(true, &status), (label, !can_toggle));
            assert_eq!(toggle(false, &status), (label, true));
            assert_eq!(step_disabled(true, &status), !can_step);
            assert!(step_disabled(false, &status));
        }
        assert!(reset_disabled(true, &Status::Ready, 0));
        assert!(!reset_disabled(true, &Status::Ready, 1));
        assert!(!reset_disabled(true, &Status::Running, 0));
        assert!(reset_disabled(false, &Status::Running, 1));
    }

    /// Custom text survives typing until its source changes; refusals expose aria-invalid.
    #[test]
    fn formula_panel_preserves_pending_input() {
        let mut session = session(Problem::Ackley);
        let first = custom(&session, None);
        assert!(!first.visible);
        assert_eq!(first.write, Some(session.custom().source()));
        assert_eq!(first.invalid, "false");
        assert_eq!(first.notice, "");
        session
            .set_custom(Landscape::parse("x+y").unwrap())
            .unwrap();
        let changed = custom(&session, Some("x-y"));
        assert!(changed.visible);
        assert_eq!(changed.write, Some("x+y"));
        session.refuse("bad edit".to_owned());
        let refused = custom(&session, Some("x+y"));
        assert_eq!(refused.write, None);
        assert_eq!(refused.invalid, "true");
        assert_eq!(refused.notice, "bad edit");
    }

    /// Problem families have the same headers, notes, and gap labels as the page.
    #[test]
    fn problem_copy_follows_the_problem_family() {
        assert_eq!(columns(&Problem::Ackley), ["x", "y", "x and y"]);
        assert_eq!(
            columns(&Problem::Cartpole),
            [
                "x: log10 step size",
                "y: log10 noise",
                "log10 step size and noise"
            ]
        );
        assert_eq!(gap_label(&Problem::Ackley), "Gap to minimum");
        assert_eq!(gap_label(&Problem::Cartpole), "Gap to lower bound");
        let custom = Problem::Custom(Arc::new(Landscape::parse("x+y").unwrap()));
        assert_eq!(gap_label(&custom), "Gap to grid minimum");
        assert_eq!(problem_note(&custom), custom.description());
        assert_eq!(
            problem_note(&Problem::Cartpole),
            Problem::Cartpole.description()
        );
        let ackley = problem_note(&Problem::Ackley);
        assert!(ackley.starts_with(Problem::Ackley.description().as_ref()));
        assert!(ackley.ends_with(&format!(" {}.", Problem::Ackley.formula())));
    }

    fn record(number: u64, origin: TrialOrigin, outcome: TrialOutcome) -> TrialRecord {
        TrialRecord {
            number,
            origin,
            outcome,
            sampler_seed: 7,
            params: vec![0.0, 0.0],
            value: 1.0,
            cost: None,
            best_so_far: None,
            policy: None,
        }
    }

    /// Scheduler events count their own transactions and the best uses row identity.
    #[test]
    fn event_counts_and_rows_follow_transactions() {
        let records = [
            record(4, TrialOrigin::Fresh, TrialOutcome::Paused { step: 2 }),
            record(4, TrialOrigin::Resume, TrialOutcome::Complete),
            record(5, TrialOrigin::Fork { parent: 4 }, TrialOutcome::Complete),
            record(6, TrialOrigin::Fresh, TrialOutcome::Pruned { step: 3 }),
            record(7, TrialOrigin::Fresh, TrialOutcome::Pruned { step: 4 }),
        ];
        assert_eq!(event_stat(SchedulerChoice::None, &records), None);
        assert_eq!(
            event_stat(SchedulerChoice::Pbt, &records),
            Some(("Forks", 1))
        );
        assert_eq!(
            event_stat(SchedulerChoice::Pb2, &records),
            Some(("Forks", 1))
        );
        assert_eq!(
            event_stat(SchedulerChoice::FreezeThaw, &records),
            Some(("Pauses", 1))
        );
        assert_eq!(
            event_stat(SchedulerChoice::Asha, &records),
            Some(("Pruned", 2))
        );
        assert_eq!(best_row(&records, Some(&records[1])), Some(1));
        assert_eq!(best_row(&records, None), None);
        assert_eq!(row_start(2, records.len()), 2);
        assert_eq!(row_start(7, records.len()), 5);
    }

    /// The browser's run and paint attributes keep their names, order, and empty values.
    #[test]
    fn data_attributes_match_the_page_contract() {
        let mut session = session(Problem::Ackley);
        assert_eq!(
            super::run_attributes(&session.controller),
            [
                ("data-state", "ready"),
                ("data-run", "ackley/random/none"),
                ("data-function", "ackley"),
                ("data-sampler", "random"),
                ("data-scheduler", "none"),
                ("data-seed", "42"),
                ("data-budget", "100"),
                ("data-trials", "0"),
                ("data-generation", "0"),
                ("data-digest", "cbf29ce484222325"),
                ("data-best", ""),
            ]
            .map(|(name, value)| (name, value.to_owned())),
        );
        assert!(session.controller.step());
        let attributes = super::run_attributes(&session.controller);
        assert_eq!(attributes[7], ("data-trials", "1".to_owned()));
        assert_eq!(
            attributes[10].1.parse::<f64>().unwrap().to_bits(),
            session.controller.best().unwrap().value.to_bits()
        );
        assert_eq!(
            super::painted_attributes(&session),
            [
                ("data-plot", ""),
                ("data-model-plot", ""),
                ("data-chart-plot", ""),
                ("data-policy-plot", ""),
                ("data-landscape-ms", ""),
                ("data-landscape", "ready"),
                ("data-model-points", ""),
                ("data-model-source", "inline"),
                ("data-model-hover", ""),
            ]
            .map(|(name, value)| (name, value.to_owned())),
        );
        // After a painted frame the plot rectangles are published, and an
        // attached worker is reported as the model's source.
        let ctx = egui::Context::default();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0))),
            ..RawInput::default()
        };
        crate::run_headless(&ctx, input, |ui| {
            session.show(ui);
        });
        let painted = super::painted_attributes(&session);
        assert_eq!(painted[0].0, "data-plot");
        assert_eq!(painted[0].1, rect_text(session.painted().function));
        assert_ne!(painted[0].1, "");
        session.set_model_service(Box::new(Idle));
        assert_eq!(
            super::painted_attributes(&session)[7],
            ("data-model-source", "worker".to_owned())
        );
    }

    /// A model service that accepts requests and never replies.
    #[derive(Debug)]
    struct Idle;

    impl ModelService for Idle {
        fn request(&mut self, _request: ModelRequest) -> Result<(), String> {
            Ok(())
        }

        fn poll(&mut self) -> Result<Vec<ModelReply>, String> {
            Ok(Vec::new())
        }
    }

    /// Geometry and progress use the page's existing attribute representation.
    #[test]
    fn painted_values_keep_browser_formats() {
        assert_eq!(rect_text(None), "");
        assert_eq!(
            rect_text(Some(Rect::from_min_max(
                Pos2::new(2.25, -0.75),
                Pos2::new(4.75, 5.5)
            ))),
            "2.2,-0.8,2.5,6.2"
        );
        assert_eq!(milliseconds(Some(0.125)), "125");
        assert_eq!(milliseconds(None), "");
        assert_eq!(landscape_progress(None), "ready");
        assert_eq!(landscape_progress(Some((2, 7))), "2/7");
        assert_eq!(pace_index(Pace::Quick), Some(3));
        assert_eq!(pace_index(Pace::Max), Some(5));
        assert_eq!(model_hover(None), "");
        assert_eq!(
            model_hover(Some(Prediction {
                mean: -2.5,
                deviation: 0.125
            })),
            "-2.5 0.125"
        );
        let problem = Problem::Custom(Arc::new(Landscape::parse("3+x*x+y*y").unwrap()));
        assert_eq!(best_stats(None, &problem), ("—".into(), "—".into()));
        assert_eq!(best_stats(Some(8.0), &problem), ("8".into(), "5".into()));
    }

    /// Replacing a generation clears the old highlight before adding any new one.
    #[test]
    fn table_highlights_follow_row_changes_and_generation() {
        let mut rows = Rows::default();
        assert!(!rows.reset(0));
        assert_eq!(rows.highlight(None), None);
        assert_eq!(
            rows.highlight(Some(1)),
            Some(Highlight {
                remove: None,
                add: Some(1)
            })
        );
        assert_eq!(rows.highlight(Some(1)), None);
        assert_eq!(
            rows.highlight(Some(2)),
            Some(Highlight {
                remove: Some(1),
                add: Some(2)
            })
        );
        assert!(!rows.reset(0));
        assert!(rows.reset(1));
        assert_eq!(
            rows.highlight(Some(2)),
            Some(Highlight {
                remove: None,
                add: Some(2)
            })
        );
        assert_eq!(
            rows.highlight(None),
            Some(Highlight {
                remove: Some(2),
                add: None
            })
        );
    }

    /// Repeated text and attributes do not write again, and startup errors stay visible.
    #[test]
    fn skips_unchanged_values_and_preserves_startup_failure() {
        let session = session(Problem::Ackley);
        let update = status_text(&session.controller, false, || None).unwrap();
        assert!(update.starts_with("Ready to run "));
        assert_eq!(
            status_text(&session.controller, false, || Some(update)),
            None
        );
        assert_eq!(
            status_text(&session.controller, true, || panic!(
                "startup error stays in place"
            )),
            None
        );
        assert!(write_text(Some("old".into()), "new"));
        assert!(!write_text(Some("same".into()), "same"));
        assert!(!write_text(None, ""));
        assert!(write_text(None, "new"));
        assert!(attribute_changed(None, "value"));
        assert!(attribute_changed(Some("old"), "value"));
        assert!(!attribute_changed(Some("value"), "value"));
        assert_eq!(
            replace_history(false, || panic!("preserve the initial URL")),
            None::<()>
        );
        assert_eq!(replace_history(true, || Some(7)), Some(7));
        assert_eq!(replace_history(true, || None), None::<()>);
    }
}
