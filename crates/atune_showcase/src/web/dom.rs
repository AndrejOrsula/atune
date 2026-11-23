//! Building [`Dom`] from the page and copying the session's state into it
//! between frames.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr;
use std::rc::Rc;

use wasm_bindgen::JsValue;
use web_sys::{
    Document, Element, HtmlButtonElement, HtmlInputElement, HtmlSelectElement, HtmlTextAreaElement,
};

use super::{Shared, startup};
use crate::app::{self, Pace, Session, View};
use crate::controller::{
    Controller, SchedulerChoice, Status, TrialOrigin, TrialOutcome, TrialRecord,
};
use crate::landscape::BrushKind;

/// The page's semantic controls and readable state, plus what has already
/// been written to them.
pub(super) struct Dom {
    document: Document,
    pub(super) root: Element,
    stage: Element,
    pub(super) toggle: HtmlButtonElement,
    pub(super) step: HtmlButtonElement,
    pub(super) reset: HtmlButtonElement,
    pub(super) problem: HtmlSelectElement,
    pub(super) sampler: HtmlSelectElement,
    pub(super) scheduler: HtmlSelectElement,
    pub(super) budget: HtmlInputElement,
    pub(super) seed: HtmlInputElement,
    pub(super) random_seed: HtmlButtonElement,
    pub(super) pace: HtmlInputElement,
    pace_label: Element,
    pub(super) map: HtmlSelectElement,
    pub(super) chart: HtmlSelectElement,
    pub(super) contours: HtmlInputElement,
    custom: Element,
    pub(super) formula: HtmlTextAreaElement,
    pub(super) apply: HtmlButtonElement,
    pub(super) brush: HtmlSelectElement,
    pub(super) brush_size: HtmlSelectElement,
    formula_error: Element,
    formula_link: Element,
    run_error: Element,
    pub(super) share: Element,
    pub(super) copy: HtmlButtonElement,
    pub(super) copy_status: Element,
    status: Element,
    summary: Element,
    problem_note: Element,
    sampler_note: Element,
    scheduler_note: Element,
    trial_note: Element,
    model_note: Element,
    stat_trials: Element,
    stat_best: Element,
    stat_gap_label: Element,
    stat_gap: Element,
    stat_events_chip: Element,
    stat_events_label: Element,
    stat_events: Element,
    progress: Element,
    canvas: Element,
    rows: Element,
    column_x: Element,
    column_y: Element,
    chart_params: Element,
    /// A sentence about the last seed or trial count that could not be used
    /// as given, shared with the handlers that set it.
    pub(super) notice: Shared<Option<String>>,
    /// Whether a control has changed anything yet; until then the address
    /// bar keeps the URL the page was opened with.
    pub(super) user_changed: bool,
    written_formula: Option<String>,
    written_attributes: HashMap<(&'static str, &'static str), String>,
    pub(super) controls_enabled: bool,
    synced: Option<(u64, u64, u64)>,
    synced_generation: Option<u64>,
    synced_view: Option<(u64, u64, Pace, View, Option<BrushKind>)>,
    rendered: Vec<Element>,
    rendered_generation: u64,
    best_row: Option<usize>,
}

impl Dom {
    pub(super) fn try_new(document: &Document) -> Result<Self, String> {
        Ok(Self {
            document: document.clone(),
            root: startup::element(document, "atune-showcase")?,
            stage: startup::element(document, "atune-stage")?,
            toggle: startup::element(document, "atune-toggle")?,
            step: startup::element(document, "atune-step")?,
            reset: startup::element(document, "atune-reset")?,
            problem: startup::element(document, "atune-function")?,
            sampler: startup::element(document, "atune-sampler")?,
            scheduler: startup::element(document, "atune-scheduler")?,
            budget: startup::element(document, "atune-budget")?,
            seed: startup::element(document, "atune-seed")?,
            random_seed: startup::element(document, "atune-random-seed")?,
            pace: startup::element(document, "atune-pace")?,
            pace_label: startup::element(document, "atune-pace-label")?,
            map: startup::element(document, "atune-map")?,
            chart: startup::element(document, "atune-chart")?,
            contours: startup::element(document, "atune-contours")?,
            custom: startup::element(document, "atune-custom")?,
            formula: startup::element(document, "atune-formula")?,
            apply: startup::element(document, "atune-apply")?,
            brush: startup::element(document, "atune-brush")?,
            brush_size: startup::element(document, "atune-brush-size")?,
            formula_error: startup::element(document, "atune-formula-error")?,
            formula_link: startup::element(document, "atune-formula-link")?,
            run_error: startup::element(document, "atune-run-error")?,
            share: startup::element(document, "atune-share")?,
            copy: startup::element(document, "atune-copy")?,
            copy_status: startup::element(document, "atune-copy-status")?,
            status: startup::element(document, "atune-status")?,
            summary: startup::element(document, "atune-summary")?,
            problem_note: startup::element(document, "atune-function-note")?,
            sampler_note: startup::element(document, "atune-sampler-note")?,
            scheduler_note: startup::element(document, "atune-scheduler-note")?,
            trial_note: startup::element(document, "atune-trial-note")?,
            model_note: startup::element(document, "atune-model-note")?,
            stat_trials: startup::element(document, "atune-stat-trials")?,
            stat_best: startup::element(document, "atune-stat-best")?,
            stat_gap_label: startup::element(document, "atune-stat-gap-label")?,
            stat_gap: startup::element(document, "atune-stat-gap")?,
            stat_events_chip: startup::element(document, "atune-stat-events-chip")?,
            stat_events_label: startup::element(document, "atune-stat-events-label")?,
            stat_events: startup::element(document, "atune-stat-events")?,
            progress: startup::element(document, "atune-progress")?,
            canvas: startup::element(document, "atune_canvas")?,
            rows: startup::element(document, "atune-trials")?,
            column_x: startup::element(document, "atune-column-x")?,
            column_y: startup::element(document, "atune-column-y")?,
            chart_params: startup::element(document, "atune-chart-params")?,
            notice: Rc::new(RefCell::new(None)),
            user_changed: false,
            written_formula: None,
            written_attributes: HashMap::new(),
            controls_enabled: false,
            synced: None,
            synced_generation: None,
            synced_view: None,
            rendered: Vec::new(),
            rendered_generation: 0,
            best_row: None,
        })
    }

    /// Sets `name` on the root (`target` "root"), the stage ("stage") or the
    /// canvas ("canvas") unless it already holds `value`.
    fn attribute(&mut self, target: &'static str, name: &'static str, value: String) {
        if self.written_attributes.get(&(target, name)) == Some(&value) {
            return;
        }
        let node = match target {
            "stage" => &self.stage,
            "canvas" => &self.canvas,
            _ => &self.root,
        };
        let _ = node.set_attribute(name, &value);
        self.written_attributes.insert((target, name), value);
    }

    /// Copies the session into the page: the run state when the controller
    /// changed, so the live region announces only real changes, and the view
    /// state (painted geometry, model progress) every frame, writing only
    /// what differs.
    pub(super) fn sync(&mut self, session: &Session) {
        let controller = &session.controller;
        if self.synced_generation != Some(controller.generation()) {
            self.synced_generation = Some(controller.generation());
            self.sync_inputs(controller);
        }
        let key = (
            controller.generation(),
            controller.revision(),
            session.edits(),
        );
        if self.synced != Some(key) {
            self.synced = Some(key);
            self.sync_run(session);
        }
        self.sync_view(session);
    }

    /// Keeps page controls inert until the renderer and its event handlers
    /// have both started. Startup failure is terminal for this page load.
    pub(super) fn set_controls_enabled(&mut self, enabled: bool, session: &Session) {
        self.controls_enabled = enabled;
        let disabled = !enabled;
        self.problem.set_disabled(disabled);
        self.sampler.set_disabled(disabled);
        self.scheduler.set_disabled(disabled);
        self.budget.set_disabled(disabled);
        self.seed.set_disabled(disabled);
        self.random_seed.set_disabled(disabled);
        self.pace.set_disabled(disabled);
        self.map.set_disabled(disabled);
        self.chart.set_disabled(disabled);
        self.contours.set_disabled(disabled);
        self.formula.set_disabled(disabled);
        self.apply.set_disabled(disabled);
        self.brush.set_disabled(disabled);
        self.brush_size.set_disabled(disabled);
        self.copy.set_disabled(disabled);
        self.sync_run(session);
    }

    /// Writes the run's configuration into the controls. Runs only when the
    /// run itself changes, so it never overwrites a field being typed in.
    fn sync_inputs(&self, controller: &Controller) {
        let config = controller.config();
        self.problem.set_value(config.problem.slug());
        self.sampler.set_value(config.sampler.slug());
        self.scheduler.set_value(config.scheduler.slug());
        self.budget.set_value(&config.budget.to_string());
        self.seed.set_value(&config.seed.to_string());
        let _ = self
            .progress
            .set_attribute("max", &config.budget.to_string());
        // The table keeps its `x` and `y` columns; for CartPole the
        // headers and the chart option also say what the parameters are.
        let [column_x, column_y, chart] = match config.problem.bounds() {
            [bx, by] if config.problem.is_learner() => [
                format!("x: {}", bx.label),
                format!("y: {}", by.label),
                "log10 step size and noise".to_owned(),
            ],
            _ => ["x".to_owned(), "y".to_owned(), "x and y".to_owned()],
        };
        self.column_x.set_text_content(Some(&column_x));
        self.column_y.set_text_content(Some(&column_y));
        self.chart_params.set_text_content(Some(&chart));
    }

    fn sync_run(&mut self, session: &Session) {
        self.sync_custom(session);
        let controller = &session.controller;
        let done = controller.records().len();
        let status = controller.status();
        self.sync_toggle(status);
        self.sync_step(status);
        self.sync_reset(status, done);
        self.sync_notes(controller);
        self.sync_live_text(controller);
        self.sync_stats(controller);
        self.sync_rows(controller);
        self.sync_run_attributes(controller, status, done);
    }

    fn sync_toggle(&self, status: &Status) {
        let (label, toggle_enabled) = match status {
            Status::Ready => ("Start", true),
            Status::Running => ("Pause", true),
            Status::Paused(_) => ("Resume", true),
            Status::Done => ("Done", false),
            Status::Failed(_) => ("Stopped", false),
        };
        self.toggle.set_text_content(Some(label));
        self.toggle
            .set_disabled(!self.controls_enabled || !toggle_enabled);
    }

    fn sync_step(&self, status: &Status) {
        let enabled = matches!(status, Status::Ready | Status::Paused(_));
        self.step.set_disabled(!self.controls_enabled || !enabled);
    }

    fn sync_reset(&self, status: &Status, done: usize) {
        let disabled = !self.controls_enabled || (status == &Status::Ready && done == 0);
        self.reset.set_disabled(disabled);
    }

    fn sync_notes(&self, controller: &Controller) {
        let problem = &controller.config().problem;
        let note = if problem.landscape().is_some() || problem.is_learner() {
            problem.description().into_owned()
        } else {
            format!("{} {}.", problem.description(), problem.formula())
        };
        self.problem_note.set_text_content(Some(&note));
        self.sampler_note
            .set_text_content(Some(&controller.config().sampler_note()));
        self.scheduler_note
            .set_text_content(Some(&controller.config().scheduler_note()));
        self.trial_note
            .set_text_content(Some(&controller.config().trial_note()));
    }

    fn sync_live_text(&self, controller: &Controller) {
        // The running sentence has no trial count, so the live region speaks
        // on state changes and manual steps, not on every trial.
        if !self.root.has_attribute("data-atune-startup-failed") {
            let text = super::text::status_sentence(controller);
            if self.status.text_content().as_deref() != Some(text.as_str()) {
                self.status.set_text_content(Some(&text));
            }
        }
        self.summary
            .set_text_content(Some(&super::text::summary_sentence(controller)));
    }

    fn sync_run_attributes(&mut self, controller: &Controller, status: &Status, done: usize) {
        let config = controller.config();
        let attrs = [
            ("data-state", status.slug().to_owned()),
            ("data-run", config.key()),
            ("data-function", config.problem.slug().to_owned()),
            ("data-sampler", config.sampler.slug().to_owned()),
            ("data-scheduler", config.scheduler.slug().to_owned()),
            ("data-seed", config.seed.to_string()),
            ("data-budget", config.budget.to_string()),
            ("data-trials", done.to_string()),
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
        ];
        for (name, value) in attrs {
            self.attribute("root", name, value);
        }
    }

    /// The stat chips and the progress bar.
    fn sync_stats(&self, controller: &Controller) {
        let config = controller.config();
        let problem = &config.problem;
        let created = controller.trials_created();
        self.stat_trials
            .set_text_content(Some(&format!("{created} / {}", config.budget)));
        let _ = self.progress.set_attribute("value", &created.to_string());
        let best = controller.best();
        self.stat_best.set_text_content(Some(
            &best.map_or_else(|| "—".to_owned(), |best| app::compact(best.value)),
        ));
        self.stat_gap_label
            .set_text_content(Some(if problem.is_learner() {
                "Gap to lower bound"
            } else if problem.optimum_is_known() {
                "Gap to minimum"
            } else {
                "Gap to grid minimum"
            }));
        self.stat_gap.set_text_content(Some(&best.map_or_else(
            || "—".to_owned(),
            |best| app::compact(best.value - problem.optimum()),
        )));
        let records = controller.records();
        let count =
            |keep: &dyn Fn(&TrialRecord) -> bool| records.iter().filter(|r| keep(r)).count();
        let events = match config.scheduler {
            SchedulerChoice::None => None,
            SchedulerChoice::Pbt | SchedulerChoice::Pb2 => Some((
                "Forks",
                count(&|r| matches!(r.origin, TrialOrigin::Fork { .. })),
            )),
            SchedulerChoice::FreezeThaw => Some((
                "Pauses",
                count(&|r| matches!(r.outcome, TrialOutcome::Paused { .. })),
            )),
            _ => Some((
                "Pruned",
                count(&|r| matches!(r.outcome, TrialOutcome::Pruned { .. })),
            )),
        };
        match events {
            Some((label, n)) => {
                let _ = self.stat_events_chip.remove_attribute("hidden");
                self.stat_events_label.set_text_content(Some(label));
                self.stat_events.set_text_content(Some(&n.to_string()));
            }
            None => {
                let _ = self.stat_events_chip.set_attribute("hidden", "");
            }
        }
    }

    /// Everything that follows the view, the pace and the painted frame: the
    /// controls' state, the model note, the canvas description, the share
    /// link, and the geometry attributes the browser check reads.
    fn sync_view(&mut self, session: &Session) {
        let controller = &session.controller;
        let view = session.view;
        let key = (
            controller.generation(),
            session.edits(),
            session.pace,
            view,
            session.brush.kind,
        );
        if self.synced_view != Some(key) {
            self.synced_view = Some(key);
            let config = controller.config();
            if let Some(index) = Pace::ALL.iter().position(|pace| *pace == session.pace) {
                self.pace.set_value(&index.to_string());
            }
            let _ = self
                .pace
                .set_attribute("aria-valuetext", session.pace.label());
            self.pace_label.set_text_content(Some(session.pace.label()));
            self.map.set_value(view.map.slug());
            self.chart.set_value(view.chart.slug());
            self.contours.set_checked(view.contours);
            self.model_note
                .set_text_content(Some(&super::text::model_note(config, view.map)));
            let label = super::text::canvas_label(session);
            self.attribute("canvas", "aria-label", label);
            self.attribute("root", "data-pace", session.pace.slug().to_owned());
            self.attribute("root", "data-map", view.map.slug().to_owned());
            self.attribute("root", "data-chart", view.chart.slug().to_owned());
            self.attribute("root", "data-contours", u8::from(view.contours).to_string());
            self.attribute("stage", "data-map", view.map.slug().to_owned());
            self.attribute("stage", "data-function", config.problem.slug().to_owned());
            let link = super::query::share_query(session);
            let _ = self.share.set_attribute("href", &link);
            let _ = self.formula_link.set_attribute("href", &link);
            self.copy_status.set_text_content(None);
            if self.user_changed
                && let Some(history) = web_sys::window().and_then(|window| window.history().ok())
            {
                let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&link));
            }
        }
        let notice = self.notice.borrow().clone().unwrap_or_default();
        if self.run_error.text_content().unwrap_or_default() != notice {
            self.run_error.set_text_content(Some(&notice));
        }
        let painted = *session.painted();
        let rect = |rect: Option<egui::Rect>| {
            rect.map_or_else(String::new, |r| {
                format!(
                    "{:.1},{:.1},{:.1},{:.1}",
                    r.left(),
                    r.top(),
                    r.width(),
                    r.height()
                )
            })
        };
        self.attribute("root", "data-plot", rect(painted.function));
        self.attribute("root", "data-model-plot", rect(painted.model));
        self.attribute("root", "data-chart-plot", rect(painted.chart));
        self.attribute("root", "data-policy-plot", rect(painted.policy));
        self.attribute(
            "root",
            "data-landscape-ms",
            session
                .landscape_seconds()
                .map_or_else(String::new, |seconds| format!("{:.0}", seconds * 1000.0)),
        );
        self.attribute(
            "root",
            "data-landscape",
            session.landscape_progress().map_or_else(
                || "ready".to_owned(),
                |(done, total)| format!("{done}/{total}"),
            ),
        );
        self.attribute(
            "root",
            "data-model-points",
            session
                .model_points()
                .map_or_else(String::new, |points| points.to_string()),
        );
        self.attribute(
            "root",
            "data-model-source",
            session.model_source().to_owned(),
        );
        // `{:?}` prints the shortest text that parses back to the same bits.
        self.attribute(
            "root",
            "data-model-hover",
            session
                .model_reading()
                .map_or_else(String::new, |prediction| {
                    format!("{:?} {:?}", prediction.mean, prediction.deviation)
                }),
        );
    }

    /// Shows the formula panel for the custom function, writes the field only
    /// when the custom function itself changed (so unapplied typing survives
    /// a refusal), and refreshes the error line.
    fn sync_custom(&mut self, session: &Session) {
        let config = session.controller.config();
        let custom = config.problem.landscape().is_some();
        if custom {
            let _ = self.custom.remove_attribute("hidden");
        } else {
            let _ = self.custom.set_attribute("hidden", "");
        }
        let source = session.custom().source();
        if self.written_formula.as_deref() != Some(source) {
            self.formula.set_value(source);
            self.written_formula = Some(source.to_owned());
        }
        let notice = session.notice().unwrap_or_default();
        self.formula_error.set_text_content(Some(notice));
        let _ = self.formula.set_attribute(
            "aria-invalid",
            if notice.is_empty() { "false" } else { "true" },
        );
    }

    fn sync_rows(&mut self, controller: &Controller) {
        if self.rendered_generation != controller.generation() {
            self.rows.set_text_content(None);
            self.rendered.clear();
            self.best_row = None;
            self.rendered_generation = controller.generation();
        }
        for record in &controller.records()[self.rendered.len().min(controller.records().len())..] {
            let Ok(row) = self.document.create_element("tr") else {
                return;
            };
            for text in super::text::row_cells(record) {
                if let Ok(cell) = self.document.create_element("td") {
                    cell.set_text_content(Some(&text));
                    let _ = row.append_child(&cell);
                }
            }
            // Newest first, so the latest trial is visible without scrolling.
            let _ = self.rows.prepend_with_node_1(&row);
            self.rendered.push(row);
        }
        // A resumed trial has a second row, so match the best by its row.
        let best = controller.best().and_then(|best| {
            controller
                .records()
                .iter()
                .position(|record| ptr::eq(record, best))
        });
        if best != self.best_row {
            if let Some(old) = self.best_row.and_then(|index| self.rendered.get(index)) {
                let _ = old.class_list().remove_1("best");
            }
            if let Some(new) = best.and_then(|index| self.rendered.get(index)) {
                let _ = new.class_list().add_1("best");
            }
            self.best_row = best;
        }
    }
}
