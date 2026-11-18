//! The eframe application shell.
//!
//! Deliberately thin: it owns the study/view selection state and maps the
//! **pure** geometry from [`crate::geometry`] onto a screen [`egui::Rect`] with
//! an [`egui::Painter`]. All data→geometry logic lives in the tested geometry
//! functions; nothing here computes a chart coordinate itself, so the untested
//! surface is only the pixel mapping and the widget wiring.
//!
//! Charts are hand-drawn (no `egui_plot`) with the most stable painter
//! primitives — line segments, polylines, filled convex polygons, circles and
//! text — so the crate carries no extra plotting dependency.

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke};

use crate::data::StudyData;
use crate::derived::{Derived, History};
use crate::geometry::{self, P, bands, importance};
use crate::selection::{Selection, ViewKind};
use atune_core::id::TrialNumber;
use atune_core::storage::{OutboxRecord, SnapshotConsistency};
use atune_core::trial::FrozenTrial;
use eframe::App;
use egui::{CentralPanel, ComboBox, Painter, Panel, RichText, Ui};

/// Resolved theme colours, pulled from the viewer's egui visuals each frame so
/// the charts follow light/dark mode.
struct Palette {
    fg: Color32,
    weak: Color32,
    accent: Color32,
    marker: Color32,
    band: Color32,
}

impl Palette {
    fn new(ui: &Ui) -> Self {
        let visuals = ui.visuals();
        Self {
            fg: visuals.text_color(),
            weak: visuals.weak_text_color(),
            accent: Color32::from_rgb(0x4e, 0x9a, 0xf1),
            marker: Color32::from_rgb(0xf1, 0x9a, 0x4e),
            band: Color32::from_rgba_unmultiplied(0x4e, 0x9a, 0xf1, 48),
        }
    }
}

/// The read-only study viewer.
pub(crate) struct GuiApp {
    studies: Vec<StudyData>,
    /// Each study's chart geometry, index for index with `studies`, which
    /// never change once the viewer holds them.
    derived: Vec<Derived>,
    study: usize,
    view: ViewKind,
    /// The trial number whose fan the band view draws (falls back to the first
    /// fanned trial when invalid for the active study).
    band_trial: u64,
    /// The parameter the slice view plots (defaults to the first parameter when
    /// no route selected one).
    slice_param: String,
    growth_param: String,
}

impl GuiApp {
    /// Builds the viewer over the given studies (at least one — the demo bundles
    /// three).
    #[cfg(any(not(target_arch = "wasm32"), test))]
    pub(crate) fn new(studies: Vec<StudyData>) -> Self {
        Self::new_with_selection(studies, Selection::default())
    }

    /// Builds the viewer with a validated visual selection.
    pub(crate) fn new_with_selection(studies: Vec<StudyData>, selection: Selection) -> Self {
        Self {
            derived: studies.iter().map(|_| Derived::default()).collect(),
            studies,
            study: selection.study,
            view: selection.view,
            band_trial: selection.band_trial,
            slice_param: selection.parameter.clone(),
            growth_param: selection.parameter,
        }
    }

    /// The currently selected study's index.
    fn active_index(&self) -> usize {
        // `study` is only ever set from a bounded selector, but guard anyway so a
        // stray index can never panic.
        self.study.min(self.studies.len().saturating_sub(1))
    }

    /// The currently selected study.
    fn active(&self) -> &StudyData {
        &self.studies[self.active_index()]
    }

    /// The currently selected study's chart geometry.
    fn active_derived(&self) -> &Derived {
        &self.derived[self.active_index()]
    }

    /// Draws the whole UI into the root `ui`. Split out from
    /// [`eframe::App::ui`] so it can be driven headless by
    /// [`egui::Context::run_ui`] in tests (no window, no GPU, no
    /// `eframe::Frame`).
    pub(crate) fn render(&mut self, ui: &mut Ui) {
        let palette = Palette::new(ui);
        Panel::left("controls")
            .resizable(false)
            .default_size(214.0)
            .show(ui, |ui| self.sidebar(ui));
        CentralPanel::default().show(ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            ui.allocate_rect(rect, Sense::hover());
            let painter = ui.painter_at(rect);
            let plot = chart_plot_rect(rect);
            if plot.width() > 20.0 && plot.height() > 20.0 {
                self.draw_view(&painter, plot, &palette);
            }
        });
    }

    /// Fills the left control panel: study selector, view list and per-view
    /// controls.
    fn sidebar(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.heading("atune");
        ui.label("study viewer");
        ui.separator();

        ComboBox::from_id_salt("study")
            .selected_text(self.active().name.clone())
            .width(190.0)
            .show_ui(ui, |ui| {
                for (i, study) in self.studies.iter().enumerate() {
                    ui.selectable_value(&mut self.study, i, study.name.clone());
                }
            });
        ui.separator();

        ui.label("view");
        for kind in ViewKind::ALL {
            ui.selectable_value(&mut self.view, kind, kind.label());
        }
        ui.separator();

        self.view_controls(ui);
        ui.separator();

        self.summary(ui);
    }

    /// The per-view control (a trial picker for bands, a parameter picker for
    /// slices and growth); nothing for the views that need no selection.
    fn view_controls(&mut self, ui: &mut Ui) {
        match self.view {
            ViewKind::Bands => self.band_trial_control(ui),
            ViewKind::Slice => {
                let params = self.active_parameter_names();
                parameter_control(ui, params, &mut self.slice_param, "slice_param");
            }
            ViewKind::Growth => {
                let params = self.active_parameter_names();
                parameter_control(ui, params, &mut self.growth_param, "growth_param");
            }
            _ => {}
        }
    }

    /// The multi-seed trial picker of the bands view.
    fn band_trial_control(&mut self, ui: &mut Ui) {
        let fanned = self.active_derived().fanned_trials(self.active()).to_vec();
        let Some(&first) = fanned.first() else {
            ui.label("no multi-seed trials");
            return;
        };
        if !fanned.contains(&self.band_trial) {
            self.band_trial = first;
        }
        ui.label("trial (multi-seed)");
        ComboBox::from_id_salt("band_trial")
            .selected_text(format!("trial {}", self.band_trial))
            .show_ui(ui, |ui| {
                for number in fanned {
                    ui.selectable_value(&mut self.band_trial, number, format!("trial {number}"));
                }
            });
    }

    /// The active study's parameter names, owned so a picker can mutate `self`.
    fn active_parameter_names(&self) -> Vec<String> {
        self.active_derived()
            .parameter_names(self.active())
            .to_vec()
    }

    /// A short textual summary of the active study.
    fn summary(&self, ui: &mut Ui) {
        let data = self.active();
        ui.label(format!("objectives: {}", data.view.directions().len()));
        ui.label(format!("completed: {}", data.view.completed().count()));
        ui.label(format!("running: {}", data.view.running().count()));
        if let Some(best) = data
            .view
            .best()
            .and_then(FrozenTrial::single_objective_value)
        {
            ui.label(format!("best: {best:.4}"));
        }
        for line in summary_status_lines(data) {
            ui.label(RichText::new(line).small().weak());
        }
        ui.add_space(4.0);
        ui.label(RichText::new(source_caption(data)).small().weak());
    }

    /// Dispatches to the active view's drawing routine.
    fn draw_view(&self, painter: &Painter, plot: Rect, palette: &Palette) {
        frame(painter, plot, palette);
        let data = self.active();
        let derived = self.active_derived();
        match self.view {
            ViewKind::History => draw_history(painter, plot, palette, data, derived),
            ViewKind::Bands => self.draw_bands(painter, plot, palette, data),
            ViewKind::Parallel => draw_parallel(painter, plot, palette, data, derived),
            ViewKind::Importance => draw_importance(painter, plot, palette, data),
            ViewKind::Pareto => draw_pareto(painter, plot, palette, data, derived),
            ViewKind::Lineage => draw_lineage(painter, plot, palette, data, derived),
            ViewKind::Slice => self.draw_slice(painter, plot, palette, data, derived),
            ViewKind::Growth => self.draw_growth(painter, plot, palette, data, derived),
            ViewKind::Findings => draw_findings(painter, plot, palette, data),
        }
    }

    fn draw_bands(&self, painter: &Painter, plot: Rect, palette: &Palette, data: &StudyData) {
        let Some(trial) = data.view.get(TrialNumber::new(self.band_trial)) else {
            note(painter, plot, palette, "select a multi-seed trial");
            return;
        };
        let curves = bands::seed_curves(trial, 0);
        if curves.is_empty() {
            note(painter, plot, palette, "this trial has no per-seed fan");
            return;
        }
        let geo = bands::bands_geometry(&curves);
        // The min/max band as consecutive quads (robust for a non-convex band).
        for pair in 0..geo.lo.len().saturating_sub(1) {
            let quad = vec![
                map(plot, geo.lo[pair]),
                map(plot, geo.lo[pair + 1]),
                map(plot, geo.hi[pair + 1]),
                map(plot, geo.hi[pair]),
            ];
            painter.add(Shape::convex_polygon(quad, palette.band, Stroke::NONE));
        }
        for curve in &geo.curves {
            painter.add(Shape::line(
                screen(plot, curve),
                Stroke::new(1.0, palette.weak),
            ));
        }
        painter.add(Shape::line(
            screen(plot, &geo.mean),
            Stroke::new(2.0, palette.accent),
        ));
        axis_labels(
            painter,
            plot,
            palette,
            "step",
            "objective",
            geo.x_range,
            geo.y_range,
        );
    }

    fn draw_slice(
        &self,
        painter: &Painter,
        plot: Rect,
        palette: &Palette,
        data: &StudyData,
        derived: &Derived,
    ) {
        if data.view.directions().len() != 1 {
            note(
                painter,
                plot,
                palette,
                "slice plots need a single objective",
            );
            return;
        }
        let parameters = derived.parameter_names(data);
        if !parameters.contains(&self.slice_param) {
            let message = if self.slice_param.is_empty() {
                "no parameter is available in this study".to_owned()
            } else {
                format!(
                    "parameter `{}` is not present in this study",
                    self.slice_param
                )
            };
            note(painter, plot, palette, &message);
            return;
        }
        let cut = derived.slice(data, &self.slice_param);
        let Some(geo) = cut.as_ref() else {
            note(
                painter,
                plot,
                palette,
                "no completed trials set this parameter",
            );
            return;
        };
        for marker in &geo.markers {
            painter.circle_filled(map(plot, *marker), 4.0, palette.marker);
        }
        axis_labels(
            painter,
            plot,
            palette,
            &self.slice_param,
            "objective",
            geo.x_range,
            geo.y_range,
        );
    }

    /// View 8 — bounds over time: the range each
    /// trial was drawn from, as two step lines over the trial number. A study
    /// that never grew draws two flat lines; a grown one shows each move at
    /// the trial where it landed. The band between the lines is filled
    /// per-segment so the strip reads as the search box itself.
    fn draw_growth(
        &self,
        painter: &Painter,
        plot: Rect,
        palette: &Palette,
        data: &StudyData,
        derived: &Derived,
    ) {
        let parameters = derived.parameter_names(data);
        if !parameters.contains(&self.growth_param) {
            let message = if self.growth_param.is_empty() {
                "no parameter is available in this study".to_owned()
            } else {
                format!(
                    "parameter `{}` is not present in this study",
                    self.growth_param
                )
            };
            note(painter, plot, palette, &message);
            return;
        }
        let strip = derived.bounds(data, &self.growth_param);
        let Some(geo) = strip.as_ref() else {
            note(
                painter,
                plot,
                palette,
                "no finished trial recorded a numeric range for this parameter",
            );
            return;
        };
        for pair in geo.lows.windows(2).zip(geo.highs.windows(2)) {
            let ([l0, l1], [h0, h1]) = pair else { continue };
            let quad = vec![
                map(plot, *l0),
                map(plot, *l1),
                map(plot, *h1),
                map(plot, *h0),
            ];
            painter.add(Shape::convex_polygon(quad, palette.band, Stroke::NONE));
        }
        let line = |points: &[P], color| {
            painter.add(Shape::line(
                points.iter().map(|p| map(plot, *p)).collect(),
                Stroke::new(2.0, color),
            ));
        };
        line(&geo.lows, palette.accent);
        line(&geo.highs, palette.marker);
        axis_labels(
            painter,
            plot,
            palette,
            "trial",
            &self.growth_param,
            geo.x_range,
            geo.y_range,
        );
    }
}

/// Paints the optimization-history chart for `data` into `rect`, with the same
/// axis insets, palette and geometry the viewer's history view uses.
pub(crate) fn paint_history(ui: &Ui, rect: Rect, data: &StudyData, derived: &Derived) {
    let palette = Palette::new(ui);
    let painter = ui.painter_at(rect);
    let plot = chart_plot_rect(rect);
    if plot.width() > 20.0 && plot.height() > 20.0 {
        frame(&painter, plot, &palette);
        draw_history(&painter, plot, &palette, data, derived);
    }
}

/// Paints the two-objective Pareto chart for `data` into `rect`, with the same
/// axis insets, palette and geometry the viewer's Pareto view uses.
pub(crate) fn paint_pareto(ui: &Ui, rect: Rect, data: &StudyData, derived: &Derived) {
    let palette = Palette::new(ui);
    let painter = ui.painter_at(rect);
    let plot = chart_plot_rect(rect);
    if plot.width() > 20.0 && plot.height() > 20.0 {
        frame(&painter, plot, &palette);
        draw_pareto(&painter, plot, &palette, data, derived);
    }
}

impl App for GuiApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.render(ui);
    }
}

/// A parameter picker that defaults an empty `selected` to the first name
/// and labels a selection the active study does not have as unavailable.
fn parameter_control(ui: &mut Ui, params: Vec<String>, selected: &mut String, id: &str) {
    let Some(first) = params.first() else {
        ui.label("no parameters");
        return;
    };
    if selected.is_empty() {
        selected.clone_from(first);
    }
    let available = params.contains(selected);
    if !available {
        ui.label(format!("parameter `{selected}` unavailable in this study"));
    }
    ui.label("parameter");
    ComboBox::from_id_salt(id)
        .selected_text(if available {
            selected.clone()
        } else {
            format!("unavailable: {selected}")
        })
        .show_ui(ui, |ui| {
            for name in params {
                ui.selectable_value(selected, name.clone(), name);
            }
        });
}

// ------------------------------------------------------- per-view drawing ---

/// View 9 — the doctor's advisory findings, precomputed into
/// [`StudyData::findings`], drawn as text lines: finding stanzas in the
/// foreground colour, the `fix:`/`try:` continuation lines and the closing
/// caption weak. Text only on purpose — this is `atune doctor` in a window,
/// not a chart.
fn draw_findings(painter: &Painter, plot: Rect, palette: &Palette, data: &StudyData) {
    if data.findings.is_empty() {
        note(painter, plot, palette, "no findings for this study");
        return;
    }
    let line_height = 18.0;
    let font = FontId::monospace(13.0);
    let text_painter = painter.with_clip_rect(plot);
    let text_width = (plot.width() - 16.0).max(1.0);
    let mut y = plot.top() + 6.0;
    for line in &data.findings {
        let color = if line.starts_with("  ") || line.starts_with("Advice") {
            palette.weak
        } else {
            palette.fg
        };
        let galley = text_painter.layout(line.clone(), font.clone(), color, text_width);
        let height = galley.size().y.max(line_height);
        if y + height > plot.bottom() - 4.0 {
            text_painter.text(
                egui::pos2(plot.left() + 8.0, y),
                Align2::LEFT_TOP,
                "…",
                font,
                palette.weak,
            );
            break;
        }
        text_painter.galley(egui::pos2(plot.left() + 8.0, y), galley, color);
        y += height + 2.0;
    }
}

fn draw_history(
    painter: &Painter,
    plot: Rect,
    palette: &Palette,
    data: &StudyData,
    derived: &Derived,
) {
    if data.view.directions().len() != 1 {
        note(
            painter,
            plot,
            palette,
            "optimization history needs a single objective",
        );
        return;
    }
    let Some(History {
        points,
        geometry: geo,
    }) = derived.history(data)
    else {
        note(painter, plot, palette, "no completed trials yet");
        return;
    };
    for marker in &geo.markers {
        painter.circle_filled(map(plot, *marker), 3.5, palette.weak);
    }
    painter.add(Shape::line(
        screen(plot, &geo.best_line),
        Stroke::new(2.0, palette.accent),
    ));
    axis_labels(
        painter,
        plot,
        palette,
        "trial",
        "objective",
        (0.0, points_len_minus_one(*points)),
        geo.y_range,
    );
}

fn draw_parallel(
    painter: &Painter,
    plot: Rect,
    palette: &Palette,
    data: &StudyData,
    derived: &Derived,
) {
    let pc = derived.parallel(data);
    if pc.axes.len() < 2 || pc.lines.is_empty() {
        note(
            painter,
            plot,
            palette,
            "not enough data for parallel coordinates",
        );
        return;
    }
    let n = pc.axes.len();
    // Vertical axes.
    for (i, axis) in pc.axes.iter().enumerate() {
        let x = axis_x(i, n);
        let top = map(plot, P::new(x, 1.0));
        let bottom = map(plot, P::new(x, 0.0));
        painter.line_segment([top, bottom], Stroke::new(1.0, palette.weak));
        painter.text(
            bottom + egui::vec2(0.0, 4.0),
            Align2::CENTER_TOP,
            &axis.name,
            small(),
            palette.fg,
        );
    }
    // One polyline per trial, coloured by objective.
    for line in &pc.lines {
        let pts: Vec<Pos2> = line
            .coords
            .iter()
            .enumerate()
            .map(|(i, c)| map(plot, P::new(axis_x(i, n), *c)))
            .collect();
        painter.add(Shape::line(
            pts,
            Stroke::new(1.0, heat(frac_in(line.objective, pc.obj_range))),
        ));
    }
}

fn draw_importance(painter: &Painter, plot: Rect, palette: &Palette, data: &StudyData) {
    let bars = importance::importance_bars(&data.importances);
    if bars.is_empty() {
        note(
            painter,
            plot,
            palette,
            "importance is computed for single-objective studies",
        );
        return;
    }
    let rows = bars.len();
    for (i, bar) in bars.iter().enumerate() {
        let cy = row_center(plot, i, rows);
        let half = (plot.height() / row_count(rows)) * 0.32;
        let left = plot.left();
        let right = left + xf(bar.frac) * plot.width();
        let quad = vec![
            egui::pos2(left, cy - half),
            egui::pos2(right, cy - half),
            egui::pos2(right, cy + half),
            egui::pos2(left, cy + half),
        ];
        painter.add(Shape::convex_polygon(quad, palette.accent, Stroke::NONE));
        // Above the bar, never on it: text over the accent fill is unreadable
        // in both themes.
        let label_y = cy - half - 2.0;
        painter.text(
            egui::pos2(left + 4.0, label_y),
            Align2::LEFT_BOTTOM,
            &bar.name,
            small(),
            palette.fg,
        );
        painter.text(
            egui::pos2(plot.right(), label_y),
            Align2::RIGHT_BOTTOM,
            format!("{:.3}", bar.value),
            small(),
            palette.fg,
        );
    }
    axis_titles(painter, plot, palette, "importance", "parameter");
}

fn draw_pareto(
    painter: &Painter,
    plot: Rect,
    palette: &Palette,
    data: &StudyData,
    derived: &Derived,
) {
    if data.view.directions().len() != 2 {
        note(
            painter,
            plot,
            palette,
            "the Pareto view needs a two-objective study",
        );
        return;
    }
    let geo = derived.pareto(data);
    if geo.all.is_empty() {
        note(painter, plot, palette, "no comparable trials yet");
        return;
    }
    for point in &geo.all {
        painter.circle_filled(map(plot, *point), 3.5, palette.weak);
    }
    if geo.front.len() >= 2 {
        painter.add(Shape::line(
            screen(plot, &geo.front),
            Stroke::new(1.5, palette.accent),
        ));
    }
    for point in &geo.front {
        painter.circle_filled(map(plot, *point), 4.5, palette.accent);
    }
    axis_labels(
        painter,
        plot,
        palette,
        "objective 1",
        "objective 2",
        geo.x_range,
        geo.y_range,
    );
}

fn draw_lineage(
    painter: &Painter,
    plot: Rect,
    palette: &Palette,
    data: &StudyData,
    derived: &Derived,
) {
    let tree = derived.lineage(data);
    if tree.nodes.is_empty() {
        note(painter, plot, palette, "no trials to show a lineage for");
        return;
    }
    // Edges first, so nodes sit on top.
    for &(parent, child) in &tree.edges {
        let a = map(plot, tree.nodes[parent].pos);
        let b = map(plot, tree.nodes[child].pos);
        painter.line_segment([a, b], Stroke::new(1.0, palette.weak));
    }
    for node in &tree.nodes {
        let center = map(plot, node.pos);
        let color = if node.is_fork {
            palette.accent
        } else {
            palette.marker
        };
        painter.circle_filled(center, 9.0, color);
        painter.text(
            center,
            Align2::CENTER_CENTER,
            node.number.to_string(),
            small(),
            palette.fg,
        );
    }
}

// -------------------------------------------------------------- painting ----

/// Maps a normalized plot point onto the screen rect (y flipped so `1` is the
/// top).
fn map(plot: Rect, p: P) -> Pos2 {
    egui::pos2(
        plot.left() + xf(p.x) * plot.width(),
        plot.bottom() - xf(p.y) * plot.height(),
    )
}

/// Maps a whole polyline.
fn screen(plot: Rect, points: &[P]) -> Vec<Pos2> {
    points.iter().map(|p| map(plot, *p)).collect()
}

/// Draws the plot's left and bottom axes plus a faint border.
fn frame(painter: &Painter, plot: Rect, palette: &Palette) {
    let stroke = Stroke::new(1.0, palette.fg);
    painter.line_segment([plot.left_bottom(), plot.right_bottom()], stroke);
    painter.line_segment([plot.left_top(), plot.left_bottom()], stroke);
}

/// Writes semantic axis titles and the `x`/`y` min-max values.
fn axis_labels(
    painter: &Painter,
    plot: Rect,
    palette: &Palette,
    x_title: &str,
    y_title: &str,
    x: (f64, f64),
    y: (f64, f64),
) {
    painter.text(
        plot.left_bottom() + egui::vec2(-4.0, 0.0),
        Align2::RIGHT_CENTER,
        format!("{:.2}", y.0),
        small(),
        palette.fg,
    );
    painter.text(
        plot.left_top() + egui::vec2(-4.0, 0.0),
        Align2::RIGHT_CENTER,
        format!("{:.2}", y.1),
        small(),
        palette.fg,
    );
    painter.text(
        plot.left_bottom() + egui::vec2(0.0, 14.0),
        Align2::CENTER_CENTER,
        format!("{:.2}", x.0),
        small(),
        palette.fg,
    );
    painter.text(
        plot.right_bottom() + egui::vec2(0.0, 14.0),
        Align2::CENTER_CENTER,
        format!("{:.2}", x.1),
        small(),
        palette.fg,
    );
    axis_titles(painter, plot, palette, x_title, y_title);
}

fn axis_titles(painter: &Painter, plot: Rect, palette: &Palette, x_title: &str, y_title: &str) {
    let (x_title_pos, y_title_pos) = axis_title_positions(plot);
    painter.text(
        x_title_pos,
        Align2::CENTER_CENTER,
        x_title,
        small(),
        palette.fg,
    );
    painter.text(
        y_title_pos,
        Align2::LEFT_CENTER,
        y_title,
        small(),
        palette.fg,
    );
}

/// Reserves enough room around the plot for endpoint ticks and semantic titles.
fn chart_plot_rect(rect: Rect) -> Rect {
    Rect::from_min_max(
        egui::pos2(rect.left() + 52.0, rect.top() + 24.0),
        egui::pos2(rect.right() - 14.0, rect.bottom() - 48.0),
    )
}

/// Places the horizontal title below its endpoint values and the vertical title
/// above the plot, within the space reserved by [`chart_plot_rect`].
fn axis_title_positions(plot: Rect) -> (Pos2, Pos2) {
    (
        egui::pos2(plot.center().x, plot.bottom() + 34.0),
        egui::pos2(plot.left() + 2.0, plot.top() - 12.0),
    )
}

/// Centres a short message in the plot area.
fn note(painter: &Painter, plot: Rect, palette: &Palette, text: &str) {
    painter.text(
        plot.center(),
        Align2::CENTER_CENTER,
        text,
        small(),
        palette.fg,
    );
}

/// The x fraction of parallel-coordinates / lineage axis `i` of `n`.
///
/// Keep a small inset at both edges so the categorical axis labels (especially
/// the trailing `objective` axis) remain fully visible at the plot boundary.
fn axis_x(i: usize, n: usize) -> f64 {
    0.03 + 0.94 * geometry::index_fraction(i, n)
}

/// The vertical centre of importance-bar row `i` of `rows`.
fn row_center(plot: Rect, i: usize, rows: usize) -> f32 {
    let step = plot.height() / row_count(rows);
    plot.top() + step * (rowf(i) + 0.5)
}

/// A tiny proportional font for axis and node labels.
fn small() -> FontId {
    FontId::proportional(11.0)
}

/// The last-index bound `n - 1` as an `f64`, for the history x-axis label.
#[expect(clippy::cast_precision_loss, reason = "trial counts are tiny")]
fn points_len_minus_one(n: usize) -> f64 {
    n.saturating_sub(1) as f64
}

/// `objective`'s position in `(lo, hi)`, clamped to `[0, 1]`.
fn frac_in(value: f64, range: (f64, f64)) -> f64 {
    geometry::norm(value, range.0, range.1).clamp(0.0, 1.0)
}

/// A blue→red heat colour for a fraction in `[0, 1]`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "channels are computed in [0, 255] then narrowed to the u8 they represent"
)]
fn heat(frac: f64) -> Color32 {
    let f = frac.clamp(0.0, 1.0) as f32;
    let r = (60.0 + 190.0 * f) as u8;
    let g = (90.0 + 40.0 * (1.0 - (2.0 * f - 1.0).abs())) as u8;
    let b = (210.0 - 170.0 * f) as u8;
    Color32::from_rgb(r, g, b)
}

/// `f64` narrowing helper for the egui `f32` boundary.
#[expect(
    clippy::cast_possible_truncation,
    reason = "plot coordinates are bounded"
)]
fn xf(x: f64) -> f32 {
    x as f32
}

/// Row count / index as `f32`, for bar layout.
#[expect(clippy::cast_precision_loss, reason = "importance-bar counts are tiny")]
fn row_count(rows: usize) -> f32 {
    rows.max(1) as f32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "importance-bar indices are tiny"
)]
fn rowf(i: usize) -> f32 {
    i as f32
}

// ------------------------------------------------------------- selectors ----

/// The status line distinguishes bundled fixtures from an explicitly loaded
/// storage spec; a loaded study must never present itself as demo data.
fn source_caption(data: &StudyData) -> String {
    format!("read-only · {}", data.source)
}

/// Status lines that make observer guarantees and incomplete terminal work
/// visible in every loaded study, including the findings view.
fn summary_status_lines(data: &StudyData) -> Vec<String> {
    let consistency = match data.consistency {
        SnapshotConsistency::Atomic => "snapshot: atomic".to_owned(),
        SnapshotConsistency::BestEffort => {
            "snapshot: BEST EFFORT (non-atomic observation)".to_owned()
        }
    };
    let mut lines = vec![consistency];
    if !data.pending_finalizations.is_empty() {
        lines.push(format!(
            "pending finalizations: {}",
            data.pending_finalizations.len()
        ));
        lines.extend(data.pending_finalizations.iter().map(pending_line));
    }
    lines
}

fn pending_line(record: &OutboxRecord) -> String {
    format!(
        "trial {} · finalization {:?} · effects {}/{}",
        record.key.trial_id().get(),
        record.phase,
        record.completed_effects.len(),
        record.intent.effects.len()
    )
}

#[cfg(test)]
mod tests {
    use super::{
        GuiApp, Selection, ViewKind, axis_title_positions, chart_plot_rect, source_caption,
        summary_status_lines,
    };
    use crate::data::StudyData;
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, WorkerId};
    use atune_core::space::SpacePolicy;
    use atune_core::storage::{
        FinalizationIntent, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPhase,
        OutboxRecord, SnapshotConsistency, TerminalOutcome,
    };
    use atune_core::study::{Direction, StudyView};
    use egui::{Context, FullOutput, RawInput, Rect};
    use std::collections::BTreeMap;

    /// One headless pass over the viewer. No renderer consumes its texture
    /// updates (the font atlas), so they are discarded on purpose: since egui
    /// 0.36 dropping an unapplied `TexturesDelta` fails a debug assertion.
    fn run_headless(ctx: &Context, input: RawInput, app: &mut GuiApp) -> FullOutput {
        let mut output = ctx.run_ui(input, |ui| app.render(ui));
        output.textures_delta.clear();
        output
    }

    /// A headless frame with a real screen rect (no window, no GPU): every view,
    /// on every demo study, must render without panicking. This exercises the
    /// full paint path — the pixel mapping the geometry tests do not cover.
    #[test]
    fn every_view_renders_headless_without_panicking() {
        for study in 0..demo::demo_studies().len() {
            for view in ViewKind::ALL {
                let mut app = GuiApp::new(demo::demo_studies());
                app.study = study;
                app.view = view;
                let ctx = Context::default();
                let input = RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(900.0, 640.0),
                    )),
                    ..Default::default()
                };
                let output = run_headless(&ctx, input, &mut app);
                assert!(
                    !output.shapes.is_empty(),
                    "view {view:?} on study {study} drew nothing"
                );
            }
        }
    }

    #[test]
    fn chart_axis_titles_fit_the_reserved_margins() {
        let bounds = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 700.0));
        let plot = chart_plot_rect(bounds);
        let (x_title, y_title) = axis_title_positions(plot);
        assert!(x_title.x > plot.left() && x_title.x < plot.right());
        assert!(x_title.y > plot.bottom() && x_title.y < bounds.bottom());
        assert!(y_title.x > plot.left() && y_title.x < plot.right());
        assert!(y_title.y > bounds.top() && y_title.y < plot.top());
    }

    #[test]
    fn the_active_study_is_always_in_bounds() {
        let mut app = GuiApp::new(demo::demo_studies());
        app.study = 999; // out of range on purpose
        assert_eq!(
            app.active().view.completed().count(),
            demo::demo_studies()
                .last()
                .unwrap()
                .view
                .completed()
                .count(),
            "clamps to the last study"
        );
    }

    #[test]
    fn the_demo_status_names_its_source() {
        let data = demo::demo_studies().remove(0);
        assert_eq!(source_caption(&data), "read-only · bundled demo data");
    }

    #[test]
    fn the_loaded_status_names_its_storage_spec() {
        let mut data = demo::demo_studies().remove(0);
        data.source = "storage `experiment.atj`".to_owned();
        assert_eq!(
            source_caption(&data),
            "read-only · storage `experiment.atj`"
        );
    }

    #[test]
    fn best_effort_observations_are_explicitly_labeled() {
        let mut data = demo::demo_studies().remove(0);
        data.consistency = SnapshotConsistency::BestEffort;
        assert_eq!(
            summary_status_lines(&data),
            vec!["snapshot: BEST EFFORT (non-atomic observation)"],
        );
        let ctx = Context::default();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let mut app = GuiApp::new(vec![data]);
        let output = run_headless(&ctx, input, &mut app);
        assert!(
            output
                .shapes
                .iter()
                .any(|clipped| painted_text(&clipped.shape, "BEST EFFORT")),
            "best-effort consistency is painted in the summary"
        );
    }

    #[test]
    fn pending_finalization_status_includes_phase_and_effect_progress() {
        let mut data = demo::demo_studies().remove(0);
        let key = OutboxKey::new(TrialId::new(7), WorkerId::new(2), 3);
        data.pending_finalizations.push(OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![1.0]),
            phase: OutboxPhase::Scheduler,
            intent: FinalizationIntent::new()
                .with_effect(OutboxEffectIntent::new_with_resume(0, TrialId::new(8))),
            completed_effects: vec![OutboxEffectKey::new(key, 0)],
        });
        let lines = summary_status_lines(&data);
        assert_eq!(lines[1], "pending finalizations: 1");
        assert_eq!(lines[2], "trial 7 · finalization Scheduler · effects 1/1");

        let ctx = Context::default();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let mut app = GuiApp::new(vec![data]);
        let output = run_headless(&ctx, input, &mut app);
        assert!(!output.shapes.is_empty(), "pending status still renders");
        assert!(
            output
                .shapes
                .iter()
                .any(|clipped| painted_text(&clipped.shape, "finalization Scheduler")),
            "pending phase is painted in the summary"
        );
    }

    #[test]
    fn an_unavailable_selected_parameter_paints_explicit_no_data() {
        let studies = demo::demo_studies();
        let route = BTreeMap::from([
            (String::from("view"), vec![String::from("slice")]),
            (String::from("param"), vec![String::from("missing")]),
        ]);
        let selection = Selection::from_map(&route, &studies)
            .expect("unavailable parameter remains a valid route")
            .expect("route present");
        let mut app = GuiApp::new_with_selection(studies, selection);
        let ctx = Context::default();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let output = run_headless(&ctx, input, &mut app);
        assert!(
            output
                .shapes
                .iter()
                .any(|clipped| painted_text(&clipped.shape, "parameter `missing` is not present")),
            "an unavailable selection must be visible instead of silently switching"
        );
        assert_eq!(app.slice_param, "missing");
    }

    #[test]
    fn every_view_renders_an_empty_study_headlessly() {
        let data = StudyData {
            name: "empty".to_owned(),
            source: "fixture".to_owned(),
            consistency: SnapshotConsistency::Atomic,
            pending_finalizations: Vec::new(),
            view: StudyView::new(StudyId::new(8), vec![Direction::Minimize], None),
            policies: SpacePolicy::new(),
            importances: Vec::new(),
            findings: Vec::new(),
        };
        for view in ViewKind::ALL {
            let mut app = GuiApp::new_with_selection(
                vec![data.clone()],
                Selection {
                    study: 0,
                    view,
                    band_trial: 0,
                    parameter: String::new(),
                },
            );
            let ctx = Context::default();
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(900.0, 640.0),
                )),
                ..Default::default()
            };
            let output = run_headless(&ctx, input, &mut app);
            assert!(
                !output.shapes.is_empty(),
                "empty study view {view:?} drew nothing"
            );
        }
    }

    #[cfg(all(feature = "system", not(target_arch = "wasm32")))]
    #[test]
    fn canonical_loaded_studies_render_constrained_views_headlessly() {
        use crate::data::{StudyData, test_support};
        use crate::geometry::{history, importance, pareto};
        use atune_core::id::TrialNumber;

        let single_fixture = test_support::copy_fixture("single.atj");
        let multi_fixture = test_support::copy_fixture("multi.atj");
        let single = StudyData::load(single_fixture.spec()).expect("load canonical single");
        let multi = StudyData::load(multi_fixture.spec()).expect("load canonical multi");
        let findings_text = single
            .findings
            .first()
            .expect("canonical findings display line")
            .clone();

        let history_points = history::history(&single.view);
        assert_eq!(
            history_points.len(),
            44,
            "malformed objective is not plotted"
        );
        assert_eq!(history_points.last().map(|point| point.best), Some(0.5));
        assert_eq!(
            single.view.best().map(|trial| trial.number),
            Some(TrialNumber::new(1))
        );
        let bars = importance::importance_bars(&single.importances);
        assert!(!bars.is_empty(), "canonical single has importance bars");
        assert!(
            bars.iter().any(|bar| bar.name == "x"),
            "importance includes the canonical x parameter"
        );

        let multi_geometry = pareto::pareto_geometry(&multi.view);
        assert_eq!(
            multi_geometry.all.len(),
            7,
            "malformed objective is omitted safely"
        );
        assert_eq!(multi_geometry.front.len(), 2);

        let ctx = Context::default();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let mut app = GuiApp::new(vec![single, multi]);
        for study in 0..2 {
            for view in ViewKind::ALL {
                app.study = study;
                app.view = view;
                let output = run_headless(&ctx, input.clone(), &mut app);
                assert!(
                    !output.shapes.is_empty(),
                    "canonical study {study} view {view:?} must render safely"
                );
            }
        }
        for (study, view, expected_text) in [
            (0, ViewKind::History, "best: 0.5000"),
            (0, ViewKind::Importance, "x"),
            (0, ViewKind::Findings, findings_text.as_str()),
            (1, ViewKind::Pareto, "canonical-multi"),
        ] {
            app.study = study;
            app.view = view;
            let output = run_headless(&ctx, input.clone(), &mut app);
            assert!(
                output
                    .shapes
                    .iter()
                    .any(|clipped| painted_text(&clipped.shape, expected_text)),
                "canonical study {study} view {view:?} must paint `{expected_text}`"
            );
        }
    }

    /// One headless frame of `app` at a desktop size, as a user first sees it.
    fn render_frame(app: &mut GuiApp) -> FullOutput {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        run_headless(&Context::default(), input, app)
    }

    fn painted(output: &FullOutput, needle: &str) -> bool {
        output
            .shapes
            .iter()
            .any(|clipped| painted_text(&clipped.shape, needle))
    }

    /// The bands picker replaces a trial the study did not fan out with its
    /// first fanned trial, and keeps one it did.
    #[test]
    fn the_bands_picker_keeps_a_fanned_trial_and_replaces_any_other() {
        let studies = demo::demo_studies();
        let (study, first, last) = studies
            .iter()
            .map(StudyData::fanned_trials)
            .enumerate()
            .find_map(|(study, fanned)| match fanned.as_slice() {
                &[first, .., last] => Some((study, first, last)),
                _ => None,
            })
            .expect("a demo study fans out at least two trials");
        for (selected, shown) in [(u64::MAX, first), (last, last)] {
            let mut app = GuiApp::new(studies.clone());
            app.study = study;
            app.view = ViewKind::Bands;
            app.band_trial = selected;
            let output = render_frame(&mut app);
            assert_eq!(
                app.band_trial, shown,
                "band trial after selecting {selected}"
            );
            assert!(
                painted(&output, "trial (multi-seed)"),
                "the bands view shows its trial picker"
            );
        }
    }

    /// Both parameter pickers default an empty selection to the study's first
    /// parameter, which is available, so no unavailable warning is shown.
    #[test]
    fn the_parameter_pickers_default_to_the_first_parameter() {
        let studies = demo::demo_studies();
        let first = studies[0]
            .parameter_names()
            .first()
            .cloned()
            .expect("the first demo study has parameters");
        for view in [ViewKind::Slice, ViewKind::Growth] {
            let mut app = GuiApp::new(studies.clone());
            app.view = view;
            let output = render_frame(&mut app);
            let selected = match view {
                ViewKind::Slice => &app.slice_param,
                _ => &app.growth_param,
            };
            assert_eq!(selected, &first, "{view:?} defaults to the first parameter");
            assert!(
                !painted(&output, "unavailable in this study"),
                "{view:?} warns about an available parameter"
            );
        }
    }

    /// Both parameter pickers keep a selection the study does not have and say
    /// so in the sidebar, rather than silently switching.
    #[test]
    fn the_parameter_pickers_label_an_unavailable_selection() {
        for view in [ViewKind::Slice, ViewKind::Growth] {
            let mut app = GuiApp::new(demo::demo_studies());
            app.view = view;
            app.slice_param = String::from("missing");
            app.growth_param = String::from("missing");
            let output = render_frame(&mut app);
            assert!(
                painted(&output, "parameter `missing` unavailable in this study"),
                "{view:?} labels the unavailable selection"
            );
            assert!(
                painted(&output, "unavailable: missing"),
                "{view:?} shows the unavailable selection in its picker"
            );
        }
    }

    fn painted_text(shape: &egui::Shape, needle: &str) -> bool {
        match shape {
            egui::Shape::Text(text) => text.galley.text().contains(needle),
            egui::Shape::Vec(shapes) => shapes.iter().any(|shape| painted_text(shape, needle)),
            _ => false,
        }
    }
}
