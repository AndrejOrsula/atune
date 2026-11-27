//! Building [`Dom`] from the page and copying the session's state into it
//! between frames.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use web_sys::wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    Document, Element, HtmlButtonElement, HtmlInputElement, HtmlSelectElement, HtmlTextAreaElement,
};

use super::{Shared, startup};
use crate::app::Session;
use crate::controller::{Controller, Status, TrialRecord};
use crate::page::{controls, text, view};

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
    synced: view::Sync,
    rendered: Vec<Element>,
    rendered_rows: view::Rows,
}

/// Binds required elements in page order, checking each field's declared type.
macro_rules! bind_elements {
    ($document:expr; $($field:ident: $kind:ty = $id:literal,)+; $($state:ident: $value:expr,)+) => {{
        let [$($field),+] = startup::elements($document, [$(($id, startup::checked::<$kind>)),+])?;
        // Each position was checked against the type used here.
        Ok(Self {
            $($field: $field.unchecked_into::<$kind>(),)+
            $($state: $value,)+
        })
    }};
}

impl Dom {
    pub(super) fn try_new(document: &Document) -> Result<Self, String> {
        bind_elements!(document;
            root: Element = "atune-showcase",
            stage: Element = "atune-stage",
            toggle: HtmlButtonElement = "atune-toggle",
            step: HtmlButtonElement = "atune-step",
            reset: HtmlButtonElement = "atune-reset",
            problem: HtmlSelectElement = "atune-function",
            sampler: HtmlSelectElement = "atune-sampler",
            scheduler: HtmlSelectElement = "atune-scheduler",
            budget: HtmlInputElement = "atune-budget",
            seed: HtmlInputElement = "atune-seed",
            random_seed: HtmlButtonElement = "atune-random-seed",
            pace: HtmlInputElement = "atune-pace",
            pace_label: Element = "atune-pace-label",
            map: HtmlSelectElement = "atune-map",
            chart: HtmlSelectElement = "atune-chart",
            contours: HtmlInputElement = "atune-contours",
            custom: Element = "atune-custom",
            formula: HtmlTextAreaElement = "atune-formula",
            apply: HtmlButtonElement = "atune-apply",
            brush: HtmlSelectElement = "atune-brush",
            brush_size: HtmlSelectElement = "atune-brush-size",
            formula_error: Element = "atune-formula-error",
            formula_link: Element = "atune-formula-link",
            run_error: Element = "atune-run-error",
            share: Element = "atune-share",
            copy: HtmlButtonElement = "atune-copy",
            copy_status: Element = "atune-copy-status",
            status: Element = "atune-status",
            summary: Element = "atune-summary",
            problem_note: Element = "atune-function-note",
            sampler_note: Element = "atune-sampler-note",
            scheduler_note: Element = "atune-scheduler-note",
            trial_note: Element = "atune-trial-note",
            model_note: Element = "atune-model-note",
            stat_trials: Element = "atune-stat-trials",
            stat_best: Element = "atune-stat-best",
            stat_gap_label: Element = "atune-stat-gap-label",
            stat_gap: Element = "atune-stat-gap",
            stat_events_chip: Element = "atune-stat-events-chip",
            stat_events_label: Element = "atune-stat-events-label",
            stat_events: Element = "atune-stat-events",
            progress: Element = "atune-progress",
            canvas: Element = "atune_canvas",
            rows: Element = "atune-trials",
            column_x: Element = "atune-column-x",
            column_y: Element = "atune-column-y",
            chart_params: Element = "atune-chart-params",
            ;
            document: document.clone(),
            notice: Rc::new(RefCell::new(None)),
            user_changed: false,
            written_formula: None,
            written_attributes: HashMap::new(),
            controls_enabled: false,
            synced: view::Sync::default(),
            rendered: Vec::new(),
            rendered_rows: view::Rows::default(),
        )
    }

    /// Reports whether event handlers should act on controls.
    pub(super) fn accepts_controls(&self) -> bool {
        controls::accepts_controls(self.controls_enabled, || self.startup_failed())
    }

    fn startup_failed(&self) -> bool {
        self.root.has_attribute("data-atune-startup-failed")
    }

    fn root_attribute(&mut self, name: &'static str, value: String) {
        attribute(
            &mut self.written_attributes,
            &self.root,
            "root",
            name,
            value,
        );
    }

    /// Copies the changed run state and the latest painted frame to the DOM.
    pub(super) fn sync(&mut self, session: &Session) {
        if self.synced.inputs_changed(&session.controller) {
            self.sync_inputs(&session.controller);
        }
        self.sync_changed_run(session);
        self.sync_view(session);
    }

    fn sync_changed_run(&mut self, session: &Session) {
        if self.synced.run_changed(session) {
            self.sync_run(session);
        }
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
        let [column_x, column_y, chart] = view::columns(&config.problem);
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
        self.sync_run_attributes(controller);
    }

    fn sync_toggle(&self, status: &Status) {
        let (label, disabled) = view::toggle(self.controls_enabled, status);
        self.toggle.set_text_content(Some(label));
        self.toggle.set_disabled(disabled);
    }

    fn sync_step(&self, status: &Status) {
        self.step
            .set_disabled(view::step_disabled(self.controls_enabled, status));
    }

    fn sync_reset(&self, status: &Status, done: usize) {
        self.reset
            .set_disabled(view::reset_disabled(self.controls_enabled, status, done));
    }

    fn sync_notes(&self, controller: &Controller) {
        let note = view::problem_note(&controller.config().problem);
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
        if let Some(text) = view::status_text(controller, self.startup_failed(), || {
            self.status.text_content()
        }) {
            self.status.set_text_content(Some(&text));
        }
        self.summary
            .set_text_content(Some(&text::summary_sentence(controller)));
    }

    fn sync_run_attributes(&mut self, controller: &Controller) {
        for (name, value) in view::run_attributes(controller) {
            self.root_attribute(name, value);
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
        let (best, gap) = view::best_stats(controller.best().map(|record| record.value), problem);
        self.stat_best.set_text_content(Some(&best));
        self.stat_gap_label
            .set_text_content(Some(view::gap_label(problem)));
        self.stat_gap.set_text_content(Some(&gap));
        self.sync_event_stat(view::event_stat(config.scheduler, controller.records()));
    }

    fn sync_event_stat(&self, events: Option<(&str, usize)>) {
        if let Some((label, n)) = events {
            let _ = self.stat_events_chip.remove_attribute("hidden");
            self.stat_events_label.set_text_content(Some(label));
            self.stat_events.set_text_content(Some(&n.to_string()));
        } else {
            let _ = self.stat_events_chip.set_attribute("hidden", "");
        }
    }

    /// Everything that follows the view, the pace and the painted frame: the
    /// controls' state, the model note, the canvas description, the share
    /// link, and the geometry attributes the browser check reads.
    fn sync_view(&mut self, session: &Session) {
        if self.synced.view_changed(session) {
            self.sync_view_controls(session);
        }
        self.sync_run_notice();
        self.sync_painted(session);
    }

    fn sync_view_controls(&mut self, session: &Session) {
        let config = session.controller.config();
        let view = session.view;
        if let Some(index) = view::pace_index(session.pace) {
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
            .set_text_content(Some(&text::model_note(config, view.map)));
        attribute(
            &mut self.written_attributes,
            &self.canvas,
            "canvas",
            "aria-label",
            text::canvas_label(session),
        );
        self.root_attribute("data-pace", session.pace.slug().to_owned());
        self.root_attribute("data-map", view.map.slug().to_owned());
        self.root_attribute("data-chart", view.chart.slug().to_owned());
        self.root_attribute("data-contours", u8::from(view.contours).to_string());
        attribute(
            &mut self.written_attributes,
            &self.stage,
            "stage",
            "data-map",
            view.map.slug().to_owned(),
        );
        attribute(
            &mut self.written_attributes,
            &self.stage,
            "stage",
            "data-function",
            config.problem.slug().to_owned(),
        );
        self.sync_share(session);
    }

    fn sync_share(&self, session: &Session) {
        let link = super::query::share_query(session);
        let _ = self.share.set_attribute("href", &link);
        let _ = self.formula_link.set_attribute("href", &link);
        self.copy_status.set_text_content(None);
        if let Some(history) = view::replace_history(self.user_changed, || {
            web_sys::window().and_then(|window| window.history().ok())
        }) {
            let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&link));
        }
    }

    fn sync_run_notice(&self) {
        let notice = self.notice.borrow().clone().unwrap_or_default();
        if view::write_text(self.run_error.text_content(), &notice) {
            self.run_error.set_text_content(Some(&notice));
        }
    }

    fn sync_painted(&mut self, session: &Session) {
        for (name, value) in view::painted_attributes(session) {
            self.root_attribute(name, value);
        }
    }

    /// Shows the custom formula and refreshes its validation feedback.
    fn sync_custom(&mut self, session: &Session) {
        let custom = view::custom(session, self.written_formula.as_deref());
        show(&self.custom, custom.visible);
        if let Some(source) = custom.write {
            self.formula.set_value(source);
            self.written_formula = Some(source.to_owned());
        }
        self.formula_error.set_text_content(Some(custom.notice));
        let _ = self.formula.set_attribute("aria-invalid", custom.invalid);
    }

    fn sync_rows(&mut self, controller: &Controller) {
        if self.rendered_rows.reset(controller.generation()) {
            self.rows.set_text_content(None);
            self.rendered.clear();
        }
        let records = controller.records();
        let start = view::row_start(self.rendered.len(), records.len());
        let appended = records[start..]
            .iter()
            .try_for_each(|record| self.prepend_row(record));
        let _ = appended.map(|()| self.sync_best(view::best_row(records, controller.best())));
    }

    fn prepend_row(&mut self, record: &TrialRecord) -> Result<(), JsValue> {
        let row = self.document.create_element("tr")?;
        append_cells(&self.document, &row, text::row_cells(record));
        // Newest first, so the latest trial is visible without scrolling.
        let _ = self.rows.prepend_with_node_1(&row);
        self.rendered.push(row);
        Ok(())
    }

    fn sync_best(&mut self, best: Option<usize>) {
        if let Some(change) = self.rendered_rows.highlight(best) {
            self.set_best(change.remove, |row| {
                let _ = row.class_list().remove_1("best");
            });
            self.set_best(change.add, |row| {
                let _ = row.class_list().add_1("best");
            });
        }
    }

    fn set_best(&self, index: Option<usize>, write: impl FnOnce(&Element)) {
        if let Some(row) = index.and_then(|index| self.rendered.get(index)) {
            write(row);
        }
    }
}

/// Sets an attribute unless the same value has already been written.
fn attribute(
    written: &mut HashMap<(&'static str, &'static str), String>,
    node: &Element,
    target: &'static str,
    name: &'static str,
    value: String,
) {
    if view::attribute_changed(written.get(&(target, name)).map(String::as_str), &value) {
        let _ = node.set_attribute(name, &value);
        written.insert((target, name), value);
    }
}

fn show(element: &Element, visible: bool) {
    if visible {
        let _ = element.remove_attribute("hidden");
    } else {
        let _ = element.set_attribute("hidden", "");
    }
}

fn append_cells(document: &Document, row: &Element, cells: Vec<String>) {
    for text in cells {
        append_cell(document, row, &text);
    }
}

fn append_cell(document: &Document, row: &Element, text: &str) {
    if let Ok(cell) = document.create_element("td") {
        cell.set_text_content(Some(text));
        let _ = row.append_child(&cell);
    }
}
