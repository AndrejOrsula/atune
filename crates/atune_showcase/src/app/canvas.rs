//! The panels a frame paints and the pointer input they take: the function
//! heatmap with its hover readout and brush, the model map, the chart, and
//! the policy replay.

use atune_gui::EguiChartsExt as _;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Response, Sense, Stroke};

use super::{
    BEST, Colors, NEWEST, POLICY_HOLD, POLICY_RATE, Replay, Session, TITLE_HEIGHT, TPE_GOOD,
    UNIT_UV, paint,
};
use crate::belief::{self, ModelMap};
use crate::cartpole;
use crate::chart::{self, ChartKind, Palette};
use crate::controller::{SamplerChoice, TrialRecord};
use crate::heatmap::{self, Ramp};
use crate::landscape::{BrushKind, MAX_STROKE};
use crate::problem::Problem;
use core::mem;
use egui::{CursorIcon, Ui};

impl Session {
    /// The function panel: heatmap, trials, overlays, brush and hover.
    /// Returns whether an animation wants another frame.
    pub(super) fn show_function(
        &mut self,
        ui: &Ui,
        area: Rect,
        plot: Rect,
        palette: Colors,
    ) -> bool {
        let drawing = self.drawing();
        let sense = if drawing.is_some() {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        };
        let response = ui.interact(plot, ui.scope_id().with("atune-function-map"), sense);
        if let Some(kind) = drawing {
            self.take_brush_input(ui, &response, plot, kind);
        } else {
            self.stroke.clear();
        }
        let painter = ui.painter_at(area);
        let problem = self.controller.config().problem.clone();
        let (title, subtitle) = self.function_titles(&problem, drawing);
        let to_screen = paint::screen_mapper(&problem, plot);
        paint::titles(&painter, area, plot, &title, &subtitle, palette);
        self.paint_function_background(&painter, plot, &problem, palette, &to_screen);
        self.paint_function_distribution(&painter, plot);
        let animating = self.paint_function_trials(ui, &painter, &to_screen);
        if let Some(kind) = drawing {
            self.paint_brush(ui, &painter, plot, kind, &to_screen);
        } else {
            self.paint_function_hover(response, plot, &problem);
        }
        animating
    }

    /// Paints the value map or landscape, the frame, the colour bar and the minimizers.
    fn paint_function_background(
        &self,
        painter: &Painter,
        plot: Rect,
        problem: &Problem,
        palette: Colors,
        to_screen: &impl Fn(&[f64]) -> Option<Pos2>,
    ) {
        if let Some(map) = &self.function_map {
            painter.image(map.texture.id(), plot, UNIT_UV, Color32::WHITE);
            if self.view.contours {
                paint::paint_contours(painter, plot, &map.contours, palette.contour);
            }
        } else if let Some(job) = &self.landscape {
            match &job.texture {
                Some((_, texture)) => {
                    painter.image(texture.id(), plot, UNIT_UV, Color32::WHITE);
                }
                None => {
                    painter.rect_filled(plot, 0.0, palette.empty);
                }
            }
        }
        paint::frame_and_axes(painter, plot, problem, palette);
        paint::colorbar(painter, plot, Ramp::Value);
        for minimizer in problem.minimizers() {
            if let Some(centre) = to_screen(minimizer) {
                paint::cross(painter, centre, 6.0, Stroke::new(1.5, Color32::WHITE));
            }
        }
    }

    /// Paints the CMA-ES search distribution, or the reason it is unavailable.
    fn paint_function_distribution(&mut self, painter: &Painter, plot: Rect) {
        match self.controller.cmaes_distribution() {
            Ok(Some(distribution)) => {
                self.algorithm_error = None;
                paint::paint_distribution(&painter.with_clip_rect(plot), plot, &distribution);
            }
            Ok(None) => self.algorithm_error = None,
            Err(error) => self.algorithm_error = Some(error.to_string()),
        }
        if let Some(error) = &self.algorithm_error {
            painter.text(
                egui::pos2(plot.left() + 8.0, plot.top() + 8.0),
                Align2::LEFT_TOP,
                format!("CMA-ES state unavailable: {error}"),
                FontId::proportional(12.0),
                Color32::LIGHT_RED,
            );
        }
    }

    /// Paints the trials, the TPE good set, the best trial and the newest-trial
    /// marker; returns whether the newest marker is still growing.
    fn paint_function_trials(
        &self,
        ui: &Ui,
        painter: &Painter,
        to_screen: &impl Fn(&[f64]) -> Option<Pos2>,
    ) -> bool {
        let records = self.controller.records();
        paint::paint_trials(painter, records, to_screen, true);
        if let Some(good) = belief::tpe_good(&self.controller) {
            let good_records = records.iter().filter(|r| good.contains(&r.number));
            for record in good_records {
                if let Some(at) = to_screen(&record.params) {
                    painter.circle_stroke(at, 5.5, Stroke::new(2.0, TPE_GOOD));
                }
            }
        }
        if let Some(at) = self.controller.best().and_then(|b| to_screen(&b.params)) {
            painter.circle_stroke(at, 7.5, Stroke::new(2.5, BEST));
        }
        let mut animating = false;
        if let Some(at) = records.last().and_then(|newest| to_screen(&newest.params)) {
            let radius = if self.reduced_motion || self.last_step.is_none() {
                5.0
            } else {
                let since = self.last_step.map_or(1.0, |last| {
                    (ui.input(|input| input.time) - last).clamp(0.0, 1.0)
                });
                animating = since < 0.35;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "an animation fraction in [0, 1]"
                )]
                let grow = (1.0 - (since / 0.35).min(1.0)) as f32;
                5.0 + 6.0 * grow
            };
            painter.circle_stroke(at, radius, Stroke::new(2.0, NEWEST));
        }
        animating
    }

    /// Paints the function tooltip when the pointer is over the map.
    ///
    /// Only called with no brush active, when the map senses hover alone, so
    /// the pointer cannot be dragging across it.
    fn paint_function_hover(&self, response: Response, plot: Rect, problem: &Problem) {
        let reading = response
            .hover_pos()
            .map(|pointer| self.function_reading(problem, plot, pointer));
        if let Some(lines) = reading {
            response.on_hover_ui_at_pointer(|ui| paint::tooltip(ui, &lines));
        }
    }

    /// The function panel's title and subtitle: the brush's instruction while
    /// drawing, else the value range, or a learner's sampling progress.
    fn function_titles(&self, problem: &Problem, drawing: Option<BrushKind>) -> (String, String) {
        let subtitle = match drawing {
            Some(BrushKind::Valley) => "click or drag to dig a valley".to_owned(),
            Some(BrushKind::Hill) => "click or drag to raise a hill".to_owned(),
            None => match (&self.function_map, &self.landscape) {
                (Some(map), _) => format!(
                    "darker is lower · {} to {}",
                    super::compact(map.min_value),
                    super::compact(map.max_value)
                ),
                (None, Some(job)) => format!(
                    "computing the landscape… {} of {} training runs",
                    job.sampling.done(),
                    job.sampling.total()
                ),
                (None, None) => String::new(),
            },
        };
        let title = if problem.is_learner() {
            format!("{}: mean shortfall over training", problem.label())
        } else {
            format!("{}: f(x, y)", problem.label())
        };
        (title, subtitle)
    }

    /// What the function tooltip says at `pointer`: the nearest trial within
    /// reach, else the function's value there.
    pub(super) fn function_reading(
        &self,
        problem: &Problem,
        plot: Rect,
        pointer: Pos2,
    ) -> Vec<String> {
        if let Some(record) = paint::nearest(self.controller.records(), problem, plot, pointer) {
            return paint::trial_lines(problem, record);
        }
        let Some(point) = paint::pointer_params(problem, plot, pointer) else {
            return Vec::new();
        };
        vec![
            paint::point_line(problem, point),
            format!(
                "{} = {}",
                paint::value_name(problem),
                super::compact(problem.evaluate(&point))
            ),
        ]
    }

    /// The model panel: the model map, its markers, the completed trials,
    /// and a hover reading of the prediction against the function.
    pub(super) fn show_model(&mut self, ui: &Ui, area: Rect, plot: Rect, palette: Colors) {
        let painter = ui.painter_at(area);
        let problem = self.controller.config().problem.clone();
        let map = self.view.map;
        let ready = self
            .model
            .shown
            .is_some_and(|key| key.generation == self.controller.generation() && key.map == map);
        let subtitle = self.model_subtitle(&problem, map, ready);
        let title = paint::learner_text(&problem, map.title());
        paint::titles(&painter, area, plot, &title, &subtitle, palette);
        self.paint_model_background(&painter, plot, &problem, map, palette);
        let to_screen = paint::screen_mapper(&problem, plot);
        let records = self.controller.records();
        paint::paint_trials(&painter, records, &to_screen, false);
        if let Some(at) = self.controller.best().and_then(|b| to_screen(&b.params)) {
            painter.circle_stroke(at, 7.5, Stroke::new(2.5, BEST));
        }
        if let Some(marker) = self.model.picture.as_ref().and_then(|p| p.marker) {
            let at = paint::unit_to_screen(plot, marker[0], marker[1]);
            paint::diamond(&painter, at, 7.0);
        }
        let response = ui.interact(plot, ui.scope_id().with("atune-model-map"), Sense::hover());
        let reading = response
            .hover_pos()
            .and_then(|pointer| self.model_hover_reading(&problem, plot, pointer, records));
        self.paint_model_hover(ui, response, reading);
    }

    fn model_subtitle(&self, problem: &Problem, map: ModelMap, ready: bool) -> String {
        match &self.model.picture {
            Some(picture) => {
                let whose = if self.controller.config().sampler == SamplerChoice::GpEi {
                    "GP-EI's model"
                } else {
                    "a GP"
                };
                format!(
                    "{whose} · {} trials · {}",
                    picture.points,
                    paint::learner_text(problem, map.reading())
                )
            }
            None if ready => format!("appears after {} completed trials", belief::MIN_POINTS),
            None => "fitting…".to_owned(),
        }
    }

    fn paint_model_background(
        &self,
        painter: &Painter,
        plot: Rect,
        problem: &Problem,
        map: ModelMap,
        palette: Colors,
    ) {
        let ramp = match map {
            ModelMap::Deviation => Ramp::Deviation,
            ModelMap::Improvement => Ramp::Improvement,
            ModelMap::Mean | ModelMap::Off => Ramp::Value,
        };
        if let Some(picture) = &self.model.picture {
            painter.image(picture.texture.id(), plot, UNIT_UV, Color32::WHITE);
            if self.view.contours {
                paint::paint_contours(painter, plot, &picture.contours, palette.contour);
            }
        } else {
            painter.rect_filled(plot, 0.0, palette.empty);
        }
        paint::frame_and_axes(painter, plot, problem, palette);
        paint::colorbar(painter, plot, ramp);
    }

    fn model_hover_reading(
        &self,
        problem: &Problem,
        plot: Rect,
        pointer: Pos2,
        records: &[TrialRecord],
    ) -> Option<(Vec<String>, [f64; 2], usize)> {
        self.model.picture.as_ref()?;
        if let Some(record) = paint::nearest(records, problem, plot, pointer) {
            let lines = paint::trial_lines(problem, record);
            let unit = heatmap::unit_point(problem, &record.params)?;
            let at = lines.len();
            return Some((lines, unit, at));
        }
        let point = paint::pointer_params(problem, plot, pointer)?;
        let unit = heatmap::unit_point(problem, &point)?;
        Some((
            vec![
                paint::point_line(problem, point),
                format!(
                    "{} = {}",
                    paint::value_name(problem),
                    super::compact(problem.evaluate(&point))
                ),
            ],
            unit,
            1,
        ))
    }

    fn paint_model_hover(
        &mut self,
        ui: &Ui,
        response: Response,
        reading: Option<(Vec<String>, [f64; 2], usize)>,
    ) {
        if let Some((mut lines, unit, at)) = reading {
            let prediction = self.model_prediction(unit);
            self.model.hover.reading = prediction;
            let line = prediction.map_or_else(
                || "model: …".to_owned(),
                |prediction| {
                    format!(
                        "model: {} ± {}",
                        super::compact(prediction.mean),
                        super::compact(prediction.deviation)
                    )
                },
            );
            if self.model.picture.is_none() {
                ui.ctx().request_repaint();
            }
            lines.insert(at, line);
            response.on_hover_ui_at_pointer(|ui| paint::tooltip(ui, &lines));
        }
    }

    /// The chart panel. Returns its area.
    pub(super) fn show_chart(&self, ui: &Ui, area: Rect, palette: Colors) -> Option<Rect> {
        if area.width() < 60.0 || area.height() < 60.0 {
            return None;
        }
        let painter = ui.painter_at(area);
        let config = self.controller.config();
        let problem = &config.problem;
        // CARBS minimizes value and cost together, so its study has two
        // objectives and no single best-so-far line.
        let pareto = config.sampler.has_cost();
        let (title, subtitle) = Self::chart_heading(problem, self.view.chart, pareto);
        painter.text(
            egui::pos2(area.left() + 4.0, area.top() + 2.0),
            Align2::LEFT_TOP,
            title,
            FontId::proportional(14.0),
            palette.text,
        );
        painter.text(
            egui::pos2(area.left() + 4.0, area.top() + 19.0),
            Align2::LEFT_TOP,
            subtitle,
            FontId::proportional(11.0),
            palette.weak,
        );
        let chart =
            Rect::from_min_max(egui::pos2(area.left(), area.top() + TITLE_HEIGHT), area.max);
        if self.controller.records().is_empty() {
            painter.text(
                chart.center(),
                Align2::CENTER_CENTER,
                "Press Start to run the study.",
                FontId::proportional(14.0),
                palette.weak,
            );
            return Some(area);
        }
        let colors = Palette {
            text: palette.text,
            weak: palette.weak,
            grid: palette.grid,
            point: palette.point,
            line: palette.line,
            best: BEST,
            reference: palette.reference,
        };
        match (self.view.chart, &self.observation) {
            (ChartKind::Values, Some(observed)) if pareto => {
                observed.observation.paint_pareto(ui, chart);
            }
            (ChartKind::Values, Some(observed)) => {
                observed.observation.paint_history(ui, chart);
            }
            (ChartKind::Values, None) => {}
            (ChartKind::Gap, _) => {
                chart::paint_gap(&painter, chart, &self.controller, problem.optimum(), colors);
            }
            (ChartKind::Params, _) => {
                chart::paint_params(
                    &painter,
                    chart,
                    &self.controller,
                    problem.minimizers(),
                    colors,
                );
            }
        }
        Some(area)
    }

    fn chart_heading(problem: &Problem, chart: ChartKind, pareto: bool) -> (String, String) {
        match chart {
            ChartKind::Values => Self::value_heading(pareto),
            ChartKind::Gap => (
                "Gap to the minimum".to_owned(),
                format!(
                    "value − {}, log scale; line = best so far",
                    gap_reference(problem).1
                ),
            ),
            ChartKind::Params => (
                "Where each trial looked".to_owned(),
                Self::chart_params(problem),
            ),
        }
    }

    fn chart_params(problem: &Problem) -> String {
        match problem.bounds() {
            [bx, by] if problem.is_learner() => {
                format!("{} and {} per trial", bx.label, by.label)
            }
            _ => "x and y per trial; dashed = the minimizers' coordinates".to_owned(),
        }
    }

    fn value_heading(pareto: bool) -> (String, String) {
        if pareto {
            (
                "Value against cost".to_owned(),
                "objective 1 = value, objective 2 = cost; highlighted = Pareto front".to_owned(),
            )
        } else {
            (
                "Value per trial".to_owned(),
                "dots = trial values; line = best so far".to_owned(),
            )
        }
    }

    /// The policy panel: the best completed trial's policy balancing the pole
    /// from <code>[cartpole::eval_start]\(0)</code>, replayed at
    /// [`POLICY_RATE`] and looped after [`POLICY_HOLD`], or a placeholder
    /// before the first completed trial. Under reduced motion it shows the last
    /// step only. Returns whether the animation wants another frame.
    pub(super) fn show_policy(&mut self, ui: &Ui, area: Rect, palette: Colors) -> bool {
        let now = ui.input(|input| input.time);
        let generation = self.controller.generation();
        let best = self
            .controller
            .best()
            .and_then(|best| best.policy.map(|weights| (best, weights)));
        let key = best.map(|(best, _)| (generation, best.number, best.value.to_bits()));
        if self.replay.as_ref().map(|replay| replay.key) != key {
            self.replay = best.map(|(best, weights)| Replay {
                key: (generation, best.number, best.value.to_bits()),
                number: best.number,
                params: best.params.clone(),
                states: cartpole::replay(&weights),
                started: now,
            });
        }
        let painter = ui.painter_at(area);
        let problem = &self.controller.config().problem;
        let scene = Rect::from_min_max(
            egui::pos2(area.left() + 6.0, area.top() + TITLE_HEIGHT),
            egui::pos2(area.right() - 6.0, area.bottom() - 2.0),
        );
        let Some(replay) = &self.replay else {
            paint::panel_titles(
                &painter,
                area,
                "Best policy",
                "appears after the first completed trial",
                palette,
            );
            paint::paint_cartpole(&painter, scene, None, palette);
            return false;
        };
        let params = problem
            .bounds()
            .iter()
            .zip(&replay.params)
            .map(|(bound, value)| format!("{} {value:.2}", bound.label))
            .collect::<Vec<_>>()
            .join(" · ");
        paint::panel_titles(
            &painter,
            area,
            &format!("Best policy · trial {}", replay.number),
            &params,
            palette,
        );
        let steps = replay.states.len().saturating_sub(1);
        let (step, animating) = if self.reduced_motion || steps == 0 {
            (steps, false)
        } else {
            #[expect(
                clippy::cast_precision_loss,
                reason = "an episode has at most 500 steps"
            )]
            let cycle = steps as f64 / POLICY_RATE + POLICY_HOLD;
            let elapsed = (now - replay.started).max(0.0) % cycle;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a non-negative step count below 500 plus the hold"
            )]
            let step = ((elapsed * POLICY_RATE).floor() as usize).min(steps);
            (step, true)
        };
        paint::paint_cartpole(&painter, scene, replay.states.get(step), palette);
        let ending = if steps < cartpole::MAX_STEPS as usize {
            "the pole falls"
        } else {
            "balanced to the limit"
        };
        painter.text(
            egui::pos2(area.right() - 4.0, area.top() + 2.0),
            Align2::RIGHT_TOP,
            format!("step {step} of {steps}"),
            FontId::proportional(14.0),
            palette.text,
        );
        painter.text(
            egui::pos2(area.right() - 4.0, area.top() + 19.0),
            Align2::RIGHT_TOP,
            ending,
            FontId::proportional(11.0),
            palette.weak,
        );
        animating
    }

    /// Collects a stroke over the heatmap: a click adds one term, a drag one
    /// per brush radius travelled, and releasing applies them.
    fn take_brush_input(&mut self, ui: &Ui, response: &Response, plot: Rect, kind: BrushKind) {
        if response.hovered() || response.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
        }
        let problem = self.controller.config().problem.clone();
        let to_params = |pos: Pos2| paint::pointer_params(&problem, plot, pos);
        let radius = self.brush.size.radius();
        let add = |stroke: &mut Vec<[f64; 2]>, pos: Option<Pos2>| {
            let Some(point) = pos.and_then(to_params) else {
                return;
            };
            let far = stroke
                .last()
                .is_none_or(|last| (last[0] - point[0]).hypot(last[1] - point[1]) >= radius);
            if far && stroke.len() < MAX_STROKE {
                stroke.push(point);
            }
        };
        if response.drag_started() {
            self.stroke.clear();
            add(
                &mut self.stroke,
                ui.input(|input| input.pointer.press_origin()),
            );
        }
        if response.dragged() {
            add(&mut self.stroke, response.interact_pointer_pos());
        }
        if response.drag_stopped() {
            self.finish_stroke(kind);
        } else if response.clicked() {
            self.stroke.clear();
            add(&mut self.stroke, response.interact_pointer_pos());
            self.finish_stroke(kind);
        }
    }

    pub(super) fn finish_stroke(&mut self, kind: BrushKind) {
        let points = mem::take(&mut self.stroke);
        if points.is_empty() {
            return;
        }
        let outcome = self
            .custom
            .with_stroke(kind, self.brush.size, &points)
            .and_then(|next| {
                self.set_custom(next)
                    .map_err(|error| format!("the run could not restart: {error}"))
            });
        if let Err(message) = outcome {
            self.refuse(message);
        }
    }

    /// The pending stroke and the brush under the pointer, one circle of the
    /// brush's radius each.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a brush radius in screen points fits f32"
    )]
    fn paint_brush(
        &self,
        ui: &Ui,
        painter: &Painter,
        plot: Rect,
        kind: BrushKind,
        to_screen: impl Fn(&[f64]) -> Option<Pos2>,
    ) {
        let width = self
            .controller
            .config()
            .problem
            .bounds()
            .first()
            .map_or(1.0, |bound| bound.high - bound.low);
        let radius = (self.brush.size.radius() / width) as f32 * plot.width();
        let color = match kind {
            BrushKind::Valley => NEWEST,
            BrushKind::Hill => Color32::from_rgb(0xff, 0xb3, 0x36),
        };
        // A brush near an edge reaches past the box; keep its outline inside.
        let painter = painter.with_clip_rect(plot);
        for point in &self.stroke {
            if let Some(centre) = to_screen(point) {
                painter.circle_stroke(centre, radius, Stroke::new(1.5, color));
            }
        }
        if let Some(pointer) = ui.input(|input| input.pointer.hover_pos())
            && plot.contains(pointer)
        {
            painter.circle_stroke(pointer, radius, Stroke::new(1.0, color.gamma_multiply(0.7)));
        }
    }
}

/// Names the value a run's gap is measured to, as the gap chip's label and
/// as the gap chart's reference phrase: the lower bound 0 for a learner, the
/// global minimum where it is known, and otherwise the grid's lowest value.
pub(crate) fn gap_reference(problem: &Problem) -> (&'static str, &'static str) {
    if problem.is_learner() {
        ("Gap to lower bound", "0, the lower bound")
    } else if problem.optimum_is_known() {
        ("Gap to minimum", "the global minimum")
    } else {
        ("Gap to grid minimum", "the grid's lowest value")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use egui::{Color32, Context, RawInput, Rect, Shape, TextureOptions};

    use super::super::ModelPicture;
    use super::super::paint::{screen_mapper, unit_to_screen};
    use super::super::session::palette;
    use super::Session;
    use crate::belief::ModelMap;
    use crate::controller::{Controller, RunConfig, SamplerChoice, SchedulerChoice};
    use crate::landscape::Landscape;
    use crate::problem::Problem;

    /// The gap chip and the gap chart name one reference value per problem.
    #[test]
    fn gap_reference_names_the_problem_s_reference_value() {
        assert_eq!(
            super::gap_reference(&Problem::Cartpole),
            ("Gap to lower bound", "0, the lower bound")
        );
        assert_eq!(
            super::gap_reference(&Problem::Ackley),
            ("Gap to minimum", "the global minimum")
        );
        let custom = Problem::Custom(Arc::new(Landscape::parse("x+y").unwrap()));
        assert_eq!(
            super::gap_reference(&custom),
            ("Gap to grid minimum", "the grid's lowest value")
        );
    }

    fn session_with_trial() -> Session {
        let config = RunConfig::new_with_demo(
            Problem::Rastrigin,
            SamplerChoice::Random,
            SchedulerChoice::None,
        );
        let mut controller = Controller::try_new(config).unwrap();
        assert!(controller.start());
        assert!(controller.tick());
        Session::new(controller, super::super::Pace::Max, false)
    }

    fn picture(ctx: &Context, marker: [f64; 2]) -> ModelPicture {
        ModelPicture {
            belief: None,
            points: 1,
            texture: ctx.load_texture(
                "canvas-test-model",
                egui::ColorImage::filled([1, 1], Color32::WHITE),
                TextureOptions::default(),
            ),
            contours: Vec::new(),
            marker: Some(marker),
        }
    }

    fn render_model(session: &mut Session, ctx: &Context, plot: Rect) -> egui::FullOutput {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(400.0, 300.0),
            )),
            ..Default::default()
        };
        crate::run_headless(ctx, input, |ui| {
            session.show_model(ui, plot, plot, palette(egui::Theme::Dark));
        })
    }

    #[test]
    fn model_trials_keep_the_fixed_fill_and_no_newest_ring() {
        let mut session = session_with_trial();
        let ctx = Context::default();
        let plot = Rect::from_min_max(egui::pos2(30.0, 20.0), egui::pos2(270.0, 260.0));
        let expected = screen_mapper(&session.controller.config().problem, plot)(
            &session.controller.records()[0].params,
        )
        .unwrap();

        let output = render_model(&mut session, &ctx, plot);
        let trial = output
            .shapes
            .iter()
            .find_map(|clipped| match &clipped.shape {
                Shape::Circle(circle) if circle.center == expected && circle.fill.a() == 230 => {
                    Some(circle)
                }
                _ => None,
            });
        assert!(trial.is_some(), "model trial keeps its fixed-opacity point");
        assert!(
            !output.shapes.iter().any(|clipped| matches!(
                &clipped.shape,
                Shape::Circle(circle)
                    if circle.center == expected
                        && circle.radius.to_bits() == 11.0_f32.to_bits()
            )),
            "the model map does not add the function map's newest-trial ring"
        );
    }

    #[test]
    fn model_marker_is_drawn_at_its_unit_square_position() {
        let mut session = session_with_trial();
        let ctx = Context::default();
        let plot = Rect::from_min_max(egui::pos2(30.0, 20.0), egui::pos2(270.0, 260.0));
        let marker = [0.25, 0.75];
        session.view.map = ModelMap::Mean;
        session.model.picture = Some(picture(&ctx, marker));
        let expected = unit_to_screen(plot, marker[0], marker[1]);
        let vertices = [
            expected + egui::vec2(0.0, -7.0),
            expected + egui::vec2(7.0, 0.0),
            expected + egui::vec2(0.0, 7.0),
            expected + egui::vec2(-7.0, 0.0),
        ];

        let output = render_model(&mut session, &ctx, plot);
        let marker_shapes: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|clipped| match &clipped.shape {
                Shape::Path(path)
                    if path.points.len() == 4
                        && vertices.iter().all(|vertex| {
                            path.points
                                .iter()
                                .any(|point| point.distance(*vertex) < 0.001)
                        }) =>
                {
                    Some(path)
                }
                _ => None,
            })
            .collect();
        assert_eq!(marker_shapes.len(), 2, "black and white marker outlines");
        assert!(marker_shapes.iter().all(|path| {
            vertices.iter().all(|vertex| {
                path.points
                    .iter()
                    .any(|point| point.distance(*vertex) < 0.001)
            })
        }));
    }

    #[test]
    fn model_hover_places_model_reading_between_point_and_value() {
        let mut session = session_with_trial();
        let ctx = Context::default();
        session.model.picture = Some(picture(&ctx, [0.5, 0.5]));
        let plot = Rect::from_min_max(egui::pos2(30.0, 20.0), egui::pos2(270.0, 260.0));
        let pointer = egui::pos2(90.0, 80.0);

        let (lines, unit, at) = session
            .model_hover_reading(&session.controller.config().problem, plot, pointer, &[])
            .unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!(at, 1);
        assert_eq!(
            unit.map(f64::to_bits),
            [0.25_f64.to_bits(), 0.75_f64.to_bits()]
        );
        assert!(lines[0].starts_with("x = "));
        assert!(lines[1].starts_with("f(x, y) = "));
    }
}
