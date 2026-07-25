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

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};

use crate::data::StudyData;
use crate::geometry::{P, bands, history, importance, lineage, parallel, pareto, slice};
use std::collections::BTreeSet;

/// Which chart is on screen, in the ` priority order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewKind {
    /// Optimization history + running trials.
    History,
    /// Per-seed band curves (the unique multi-seed view).
    Bands,
    /// Parallel coordinates.
    Parallel,
    /// Parameter importance (PED-ANOVA).
    Importance,
    /// Pareto front.
    Pareto,
    /// PBT lineage tree (the unique fork-genealogy view).
    Lineage,
    /// Slice plots.
    Slice,
}

impl ViewKind {
    /// Every view, in the order they appear in the sidebar.
    const ALL: [Self; 7] = [
        Self::History,
        Self::Bands,
        Self::Parallel,
        Self::Importance,
        Self::Pareto,
        Self::Lineage,
        Self::Slice,
    ];

    /// The sidebar label.
    const fn label(self) -> &'static str {
        match self {
            Self::History => "Optimization history",
            Self::Bands => "Per-seed bands",
            Self::Parallel => "Parallel coordinates",
            Self::Importance => "Parameter importance",
            Self::Pareto => "Pareto front",
            Self::Lineage => "PBT lineage",
            Self::Slice => "Slice plot",
        }
    }
}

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
    fn resolve(ui: &egui::Ui) -> Self {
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
    study: usize,
    view: ViewKind,
    /// The trial number whose fan the band view draws (falls back to the first
    /// fanned trial when invalid for the active study).
    band_trial: u64,
    /// The parameter the slice view plots (falls back to the first parameter).
    slice_param: String,
}

impl GuiApp {
    /// Builds the viewer over the given studies (at least one — the demo bundles
    /// two).
    pub(crate) fn new(studies: Vec<StudyData>) -> Self {
        Self {
            studies,
            study: 0,
            view: ViewKind::History,
            band_trial: 0,
            slice_param: String::new(),
        }
    }

    /// The currently selected study.
    fn active(&self) -> &StudyData {
        // `study` is only ever set from a bounded selector, but guard anyway so a
        // stray index can never panic.
        let index = self.study.min(self.studies.len().saturating_sub(1));
        &self.studies[index]
    }

    /// Draws the whole UI into the root `ui`. Split out from
    /// [`eframe::App::ui`] so it can be driven headless by
    /// [`egui::Context::run_ui`] in tests (no window, no GPU, no
    /// `eframe::Frame`).
    pub(crate) fn render(&mut self, ui: &mut egui::Ui) {
        let palette = Palette::resolve(ui);
        egui::Panel::left("controls")
            .resizable(false)
            .default_size(214.0)
            .show(ui, |ui| self.sidebar(ui));
        egui::CentralPanel::default().show(ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            ui.allocate_rect(rect, Sense::hover());
            let painter = ui.painter_at(rect);
            let plot = Rect::from_min_max(
                pos2(rect.left() + 52.0, rect.top() + 14.0),
                pos2(rect.right() - 14.0, rect.bottom() - 30.0),
            );
            if plot.width() > 20.0 && plot.height() > 20.0 {
                self.draw_view(&painter, plot, &palette);
            }
        });
    }

    /// Fills the left control panel: study selector, view list and per-view
    /// controls.
    fn sidebar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.heading("atune");
        ui.label("study viewer");
        ui.separator();

        egui::ComboBox::from_id_salt("study")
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
    /// slices); nothing for the views that need no selection.
    fn view_controls(&mut self, ui: &mut egui::Ui) {
        match self.view {
            ViewKind::Bands => {
                let fanned = fanned_trials(self.active());
                if fanned.is_empty() {
                    ui.label("no multi-seed trials");
                    return;
                }
                if !fanned.contains(&self.band_trial) {
                    self.band_trial = fanned[0];
                }
                ui.label("trial (multi-seed)");
                egui::ComboBox::from_id_salt("band_trial")
                    .selected_text(format!("trial {}", self.band_trial))
                    .show_ui(ui, |ui| {
                        for number in fanned {
                            ui.selectable_value(
                                &mut self.band_trial,
                                number,
                                format!("trial {number}"),
                            );
                        }
                    });
            }
            ViewKind::Slice => {
                let params = param_names(self.active());
                if params.is_empty() {
                    ui.label("no parameters");
                    return;
                }
                if !params.contains(&self.slice_param) {
                    self.slice_param.clone_from(&params[0]);
                }
                ui.label("parameter");
                egui::ComboBox::from_id_salt("slice_param")
                    .selected_text(self.slice_param.clone())
                    .show_ui(ui, |ui| {
                        for name in params {
                            ui.selectable_value(&mut self.slice_param, name.clone(), name);
                        }
                    });
            }
            _ => {}
        }
    }

    /// A short textual summary of the active study.
    fn summary(&self, ui: &mut egui::Ui) {
        let data = self.active();
        ui.label(format!("objectives: {}", data.view.directions().len()));
        ui.label(format!("completed: {}", data.view.completed().count()));
        ui.label(format!("running: {}", data.view.running().count()));
        if let Some(best) = data
            .view
            .best()
            .and_then(atune_core::trial::FrozenTrial::single_objective_value)
        {
            ui.label(format!("best: {best:.4}"));
        }
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("read-only · bundled demo data")
                .small()
                .weak(),
        );
    }

    /// Dispatches to the active view's drawing routine.
    fn draw_view(&self, painter: &egui::Painter, plot: Rect, palette: &Palette) {
        frame(painter, plot, palette);
        let data = self.active();
        match self.view {
            ViewKind::History => draw_history(painter, plot, palette, data),
            ViewKind::Bands => self.draw_bands(painter, plot, palette, data),
            ViewKind::Parallel => draw_parallel(painter, plot, palette, data),
            ViewKind::Importance => draw_importance(painter, plot, palette, data),
            ViewKind::Pareto => draw_pareto(painter, plot, palette, data),
            ViewKind::Lineage => draw_lineage(painter, plot, palette, data),
            ViewKind::Slice => self.draw_slice(painter, plot, palette, data),
        }
    }

    fn draw_bands(&self, painter: &egui::Painter, plot: Rect, palette: &Palette, data: &StudyData) {
        let Some(trial) = data
            .view
            .get(atune_core::id::TrialNumber::new(self.band_trial))
        else {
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
        axis_labels(painter, plot, palette, geo.x_range, geo.y_range);
    }

    fn draw_slice(&self, painter: &egui::Painter, plot: Rect, palette: &Palette, data: &StudyData) {
        if data.view.directions().len() != 1 {
            note(
                painter,
                plot,
                palette,
                "slice plots need a single objective",
            );
            return;
        }
        let points = slice::slice_points(&data.view, &self.slice_param, 0);
        if points.is_empty() {
            note(
                painter,
                plot,
                palette,
                "no completed trials set this parameter",
            );
            return;
        }
        let geo = slice::slice_geometry(&points);
        for marker in &geo.markers {
            painter.circle_filled(map(plot, *marker), 4.0, palette.marker);
        }
        axis_labels(painter, plot, palette, geo.x_range, geo.y_range);
    }
}

impl eframe::App for GuiApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render(ui);
    }
}

// ------------------------------------------------------- per-view drawing ---

fn draw_history(painter: &egui::Painter, plot: Rect, palette: &Palette, data: &StudyData) {
    if data.view.directions().len() != 1 {
        note(
            painter,
            plot,
            palette,
            "optimization history needs a single objective",
        );
        return;
    }
    let points = history::history(&data.view);
    if points.is_empty() {
        note(painter, plot, palette, "no completed trials yet");
        return;
    }
    let geo = history::history_geometry(&points);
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
        (0.0, points_len_minus_one(points.len())),
        geo.y_range,
    );
}

fn draw_parallel(painter: &egui::Painter, plot: Rect, palette: &Palette, data: &StudyData) {
    let pc = parallel::parallel_coords(&data.view, 0);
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
            bottom + vec2(0.0, 4.0),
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

fn draw_importance(painter: &egui::Painter, plot: Rect, palette: &Palette, data: &StudyData) {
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
            pos2(left, cy - half),
            pos2(right, cy - half),
            pos2(right, cy + half),
            pos2(left, cy + half),
        ];
        painter.add(Shape::convex_polygon(quad, palette.accent, Stroke::NONE));
        painter.text(
            pos2(left + 4.0, cy),
            Align2::LEFT_CENTER,
            &bar.name,
            small(),
            palette.fg,
        );
        painter.text(
            pos2(plot.right(), cy),
            Align2::RIGHT_CENTER,
            format!("{:.3}", bar.value),
            small(),
            palette.weak,
        );
    }
}

fn draw_pareto(painter: &egui::Painter, plot: Rect, palette: &Palette, data: &StudyData) {
    if data.view.directions().len() != 2 {
        note(
            painter,
            plot,
            palette,
            "the Pareto view needs a two-objective study",
        );
        return;
    }
    let geo = pareto::pareto_geometry(&data.view);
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
    axis_labels(painter, plot, palette, geo.x_range, geo.y_range);
}

fn draw_lineage(painter: &egui::Painter, plot: Rect, palette: &Palette, data: &StudyData) {
    let tree = lineage::lineage_tree(&atune_core::study::fork_lineage(&data.view));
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
    pos2(
        plot.left() + xf(p.x) * plot.width(),
        plot.bottom() - xf(p.y) * plot.height(),
    )
}

/// Maps a whole polyline.
fn screen(plot: Rect, points: &[P]) -> Vec<Pos2> {
    points.iter().map(|p| map(plot, *p)).collect()
}

/// Draws the plot's left and bottom axes plus a faint border.
fn frame(painter: &egui::Painter, plot: Rect, palette: &Palette) {
    let stroke = Stroke::new(1.0, palette.weak);
    painter.line_segment([plot.left_bottom(), plot.right_bottom()], stroke);
    painter.line_segment([plot.left_top(), plot.left_bottom()], stroke);
}

/// Writes the `x`/`y` min-max axis labels at the plot corners.
fn axis_labels(
    painter: &egui::Painter,
    plot: Rect,
    palette: &Palette,
    x: (f64, f64),
    y: (f64, f64),
) {
    painter.text(
        plot.left_bottom() + vec2(-4.0, 0.0),
        Align2::RIGHT_CENTER,
        format!("{:.2}", y.0),
        small(),
        palette.weak,
    );
    painter.text(
        plot.left_top() + vec2(-4.0, 0.0),
        Align2::RIGHT_CENTER,
        format!("{:.2}", y.1),
        small(),
        palette.weak,
    );
    painter.text(
        plot.left_bottom() + vec2(0.0, 14.0),
        Align2::CENTER_CENTER,
        format!("{:.2}", x.0),
        small(),
        palette.weak,
    );
    painter.text(
        plot.right_bottom() + vec2(0.0, 14.0),
        Align2::CENTER_CENTER,
        format!("{:.2}", x.1),
        small(),
        palette.weak,
    );
}

/// Centres a short message in the plot area.
fn note(painter: &egui::Painter, plot: Rect, palette: &Palette, text: &str) {
    painter.text(
        plot.center(),
        Align2::CENTER_CENTER,
        text,
        small(),
        palette.weak,
    );
}

/// The x fraction of parallel-coordinates / lineage axis `i` of `n`.
fn axis_x(i: usize, n: usize) -> f64 {
    crate::geometry::index_fraction(i, n)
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
#[allow(clippy::cast_precision_loss, reason = "trial counts are tiny")]
fn points_len_minus_one(n: usize) -> f64 {
    n.saturating_sub(1) as f64
}

/// `objective`'s position in `(lo, hi)`, clamped to `[0, 1]`.
fn frac_in(value: f64, range: (f64, f64)) -> f64 {
    crate::geometry::norm(value, range.0, range.1).clamp(0.0, 1.0)
}

/// A blue→red heat colour for a fraction in `[0, 1]`.
#[allow(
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
#[allow(
    clippy::cast_possible_truncation,
    reason = "plot coordinates are bounded"
)]
fn xf(x: f64) -> f32 {
    x as f32
}

/// Row count / index as `f32`, for bar layout.
#[allow(clippy::cast_precision_loss, reason = "importance-bar counts are tiny")]
fn row_count(rows: usize) -> f32 {
    rows.max(1) as f32
}

#[allow(
    clippy::cast_precision_loss,
    reason = "importance-bar indices are tiny"
)]
fn rowf(i: usize) -> f32 {
    i as f32
}

// ------------------------------------------------------------- selectors ----

/// The trial numbers of the active study that carry a replicate fan.
fn fanned_trials(data: &StudyData) -> Vec<u64> {
    data.view
        .all()
        .filter(|t| !t.replicates.is_empty())
        .map(|t| t.number.get())
        .collect()
}

/// Every parameter name any completed trial of the study set, in name order.
fn param_names(data: &StudyData) -> Vec<String> {
    data.view
        .completed()
        .flat_map(|t| t.params.names().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{GuiApp, ViewKind};
    use crate::demo;
    use egui::{Context, RawInput, Rect, pos2, vec2};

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
                    screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(900.0, 640.0))),
                    ..Default::default()
                };
                let output = ctx.run_ui(input, |ui| app.render(ui));
                assert!(
                    !output.shapes.is_empty(),
                    "view {view:?} on study {study} drew nothing"
                );
            }
        }
    }

    #[test]
    fn the_active_study_is_always_in_bounds() {
        let mut app = GuiApp::new(demo::demo_studies());
        app.study = 999; // out of range on purpose
        assert_eq!(
            app.active().view.directions().len(),
            2,
            "clamps to the last study"
        );
    }
}
