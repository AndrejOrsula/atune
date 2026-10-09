//! The canvas side of the demo: frame pacing and egui painting.
//!
//! [`Session`] pairs the [`Controller`] with the presentation state a frame
//! needs (pace, view options, cached textures and observation, the model map
//! being computed) and the custom function with its brush. Its
//! [`Session::show`] paints into any `egui::Ui` and takes pointer input there,
//! so the full paint, hover and drawing paths run headless in tests; the
//! browser shell only forwards frames to it.
//!
//! The canvas holds up to three panels: the function's heatmap with the
//! trials, the model map of [`crate::belief`], and a chart. The model map is
//! computed a few rows per frame within a time slice, so a large fit never
//! stalls the page.

use std::sync::Arc;

use atune_gui::StudyObservation;
use egui::{
    Align2, Color32, FontId, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, TextureHandle,
    pos2, vec2,
};

use crate::belief::{self, Belief, ModelMap};
use crate::chart::{self, ChartKind, Palette};
use crate::controller::{
    Controller, SamplerChoice, SearchDistribution, Status, TrialOutcome, TrialRecord,
};
use crate::heatmap::{self, Field, Ramp, Shaded};
use crate::landscape::{BrushKind, BrushSize, Landscape, MAX_STROKE};
use crate::problem::Problem;

/// How quickly a running study advances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pace {
    /// One trial per second.
    Crawl,
    /// Two trials per second.
    Slow,
    /// About seven trials per second.
    Normal,
    /// About fifteen trials per second.
    Quick,
    /// One trial per displayed frame.
    Fast,
    /// As many whole trials as fit a frame's time slice.
    Max,
}

impl Pace {
    /// Every pace, slowest first.
    pub const ALL: [Self; 6] = [
        Self::Crawl,
        Self::Slow,
        Self::Normal,
        Self::Quick,
        Self::Fast,
        Self::Max,
    ];

    /// The stable identifier used in URLs and form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Crawl => "crawl",
            Self::Slow => "slow",
            Self::Normal => "normal",
            Self::Quick => "quick",
            Self::Fast => "fast",
            Self::Max => "max",
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|pace| pace.slug() == slug)
    }

    /// The pace as the page names it.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Crawl => "1 trial/s",
            Self::Slow => "2 trials/s",
            Self::Normal => "7 trials/s",
            Self::Quick => "15 trials/s",
            Self::Fast => "1 trial per frame",
            Self::Max => "as fast as possible",
        }
    }

    /// The minimum time between two trials, in seconds.
    #[must_use]
    pub const fn interval(self) -> f64 {
        match self {
            Self::Crawl => 1.0,
            Self::Slow => 0.5,
            Self::Normal => 0.15,
            Self::Quick => 1.0 / 15.0,
            Self::Fast | Self::Max => 0.0,
        }
    }

    /// The time a frame may spend on trials beyond the first, in seconds.
    #[must_use]
    pub const fn frame_slice(self) -> f64 {
        match self {
            Self::Max => 0.012,
            _ => 0.0,
        }
    }
}

/// The time a frame may spend computing the model map, in seconds.
pub const MODEL_SLICE: f64 = 0.006;

/// What the canvas shows besides the function and its trials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    /// The model map, or [`ModelMap::Off`].
    pub map: ModelMap,
    /// The chart beside the maps.
    pub chart: ChartKind,
    /// Whether the maps draw contour lines.
    pub contours: bool,
}

impl Default for View {
    fn default() -> Self {
        Self {
            map: ModelMap::Mean,
            chart: ChartKind::Values,
            contours: true,
        }
    }
}

/// The custom function's drawing tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Brush {
    /// What a stroke adds, or `None` when drawing is off.
    pub kind: Option<BrushKind>,
    /// How wide each added term is.
    pub size: BrushSize,
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            kind: None,
            size: BrushSize::Medium,
        }
    }
}

/// Where the last frame painted each panel's plot, in canvas points.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Painted {
    /// The function heatmap's square.
    pub function: Option<Rect>,
    /// The model map's square.
    pub model: Option<Rect>,
    /// The chart's area.
    pub chart: Option<Rect>,
}

/// The function heatmap, built once per function.
struct FunctionMap {
    problem: Problem,
    texture: TextureHandle,
    shaded: Shaded,
    range: (f64, f64),
    contours: Vec<[[f64; 2]; 2]>,
}

/// A finished model map and the model it shows.
struct ModelPicture {
    belief: Belief,
    texture: TextureHandle,
    contours: Vec<[[f64; 2]; 2]>,
    marker: Option<[f64; 2]>,
}

/// A model map being computed row by row.
struct ModelJob {
    belief: Belief,
    size: usize,
    values: Vec<f64>,
}

/// Which run state a model map describes: generation, completed trials, and
/// map.
type ModelKey = (u64, usize, ModelMap);

/// The model map: the picture shown (or `None` while too few trials have
/// completed), the run state it describes, and the job that will replace it.
#[derive(Default)]
struct ModelState {
    shown: Option<ModelKey>,
    picture: Option<ModelPicture>,
    job: Option<(ModelKey, ModelJob)>,
}

/// The controller plus everything a frame needs to present it.
pub struct Session {
    /// The run being shown.
    pub controller: Controller,
    /// How quickly a running study advances.
    pub pace: Pace,
    /// Whether to skip decorative animation (`prefers-reduced-motion`).
    pub reduced_motion: bool,
    /// The drawing tool, active while the custom function runs.
    pub brush: Brush,
    /// What the canvas shows besides the function.
    pub view: View,
    custom: Arc<Landscape>,
    notice: Option<String>,
    edits: u64,
    stroke: Vec<[f64; 2]>,
    last_step: Option<f64>,
    observation: Option<(u64, u64, StudyObservation)>,
    function_map: Option<FunctionMap>,
    model: ModelState,
    painted: Painted,
}

impl core::fmt::Debug for Session {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Session")
            .field("controller", &self.controller)
            .field("pace", &self.pace)
            .field("reduced_motion", &self.reduced_motion)
            .field("brush", &self.brush)
            .field("view", &self.view)
            .field("custom", &self.custom.source())
            .field("notice", &self.notice)
            .field("last_step", &self.last_step)
            .field("painted", &self.painted)
            .finish_non_exhaustive()
    }
}

impl Session {
    /// Wraps a controller. The custom function starts as the controller's,
    /// if it runs one, else as the default formula.
    #[must_use]
    pub fn new(controller: Controller, pace: Pace, reduced_motion: bool) -> Self {
        let custom = controller
            .config()
            .problem
            .landscape()
            .cloned()
            .unwrap_or_else(|| Arc::new(Landscape::default_landscape()));
        Self {
            controller,
            pace,
            reduced_motion,
            brush: Brush::default(),
            view: View::default(),
            custom,
            notice: None,
            edits: 0,
            stroke: Vec::new(),
            last_step: None,
            observation: None,
            function_map: None,
            model: ModelState::default(),
            painted: Painted::default(),
        }
    }

    /// The custom function, kept while a built-in one runs.
    #[must_use]
    pub fn custom(&self) -> &Arc<Landscape> {
        &self.custom
    }

    /// Why the last stroke was refused, until the next change of the custom
    /// function.
    #[must_use]
    pub fn notice(&self) -> Option<&str> {
        self.notice.as_deref()
    }

    /// Increments whenever [`Self::custom`] or [`Self::notice`] changes, so
    /// the page refreshes its formula field only then.
    #[must_use]
    pub const fn edits(&self) -> u64 {
        self.edits
    }

    /// Where the last frame painted each panel.
    #[must_use]
    pub const fn painted(&self) -> &Painted {
        &self.painted
    }

    /// How many completed trials the model map on screen was fitted to:
    /// `Some(0)` while too few trials have completed for a model, `None`
    /// while the map is off or not yet computed for this run.
    #[must_use]
    pub fn model_points(&self) -> Option<usize> {
        let (generation, _, map) = self.model.shown?;
        (generation == self.controller.generation() && map == self.view.map && map != ModelMap::Off)
            .then(|| self.model.picture.as_ref().map_or(0, |p| p.belief.points()))
    }

    /// Records why a custom function was refused, for the page to show.
    pub fn refuse(&mut self, message: String) {
        self.notice = Some(message);
        self.edits += 1;
    }

    /// Makes `landscape` the custom function and runs it, under the current
    /// sampler and scheduler, from a reset.
    ///
    /// # Errors
    ///
    /// The study could not be created.
    pub fn set_custom(&mut self, landscape: Landscape) -> atune::Result<()> {
        self.custom = Arc::new(landscape);
        self.notice = None;
        self.edits += 1;
        self.run_custom()
    }

    /// Switches the run to the custom function and resets it.
    ///
    /// # Errors
    ///
    /// The study could not be created.
    pub fn run_custom(&mut self) -> atune::Result<()> {
        let config = self.controller.config();
        let (sampler, scheduler) = (config.sampler, config.scheduler);
        self.controller.reconfigure(
            Problem::Custom(Arc::clone(&self.custom)),
            sampler,
            scheduler,
        )
    }

    /// The brush, while the custom function runs and drawing is on.
    fn drawing(&self) -> Option<BrushKind> {
        self.brush
            .kind
            .filter(|_| self.controller.config().problem.landscape().is_some())
    }

    /// Advances a running study if its pace allows a trial at time `now`
    /// (seconds); see [`Self::advance_timed`]. Without a clock, the
    /// [`Pace::Max`] slice never runs out, so one call finishes the run.
    pub fn advance(&mut self, now: f64) -> Option<f64> {
        self.advance_timed(now, &|| now)
    }

    /// Advances a running study by one transaction if its pace allows one at
    /// time `now` (seconds), and at [`Pace::Max`] by more whole transactions
    /// while `clock` (seconds) stays within the pace's frame slice. Returns how
    /// long to wait before the next frame should run, or `None` when nothing
    /// is scheduled.
    pub fn advance_timed(&mut self, now: f64, clock: &dyn Fn() -> f64) -> Option<f64> {
        if self.controller.status() != &Status::Running {
            self.last_step = None;
            return None;
        }
        let interval = self.pace.interval();
        let due = self.last_step.is_none_or(|last| now - last >= interval);
        if due {
            let start = clock();
            self.controller.tick();
            let slice = self.pace.frame_slice();
            while slice > 0.0
                && self.controller.status() == &Status::Running
                && clock() - start < slice
            {
                self.controller.tick();
            }
            self.last_step = Some(now);
        }
        if self.controller.status() == &Status::Running {
            let elapsed = self.last_step.map_or(0.0, |last| now - last);
            Some((interval - elapsed).max(0.0))
        } else {
            self.last_step = None;
            None
        }
    }

    /// Paints every panel into the remaining space of `ui`, computing the
    /// whole model map at once. Returns whether the canvas wants another
    /// frame (an animation, or a model map in progress).
    pub fn show(&mut self, ui: &mut egui::Ui) -> bool {
        self.show_timed(ui, &|| 0.0)
    }

    /// [`Self::show`], computing the model map only while `clock` (seconds)
    /// stays within [`MODEL_SLICE`] of the frame's start.
    pub fn show_timed(&mut self, ui: &mut egui::Ui, clock: &dyn Fn() -> f64) -> bool {
        let rect = ui.available_rect_before_wrap();
        ui.allocate_rect(rect, Sense::hover());
        let panels = layout(rect, self.view.map != ModelMap::Off);
        let palette = palette(ui.visuals().dark_mode);
        self.refresh_observation();
        self.refresh_function_map(ui.ctx());
        let mut busy = false;
        if panels.model.is_some() {
            busy |= self.refresh_model(ui.ctx(), clock);
        }
        let function_plot = map_plot(panels.function);
        if let Some(plot) = function_plot {
            busy |= self.show_function(ui, panels.function, plot, palette);
        }
        let model_plot = panels.model.and_then(map_plot);
        if let (Some(area), Some(plot)) = (panels.model, model_plot) {
            self.show_model(ui, area, plot, palette);
        }
        let chart = self.show_chart(ui, panels.chart, palette);
        self.painted = Painted {
            function: function_plot,
            model: model_plot,
            chart,
        };
        busy
    }

    fn refresh_observation(&mut self) {
        let key = (self.controller.generation(), self.controller.revision());
        if self
            .observation
            .as_ref()
            .is_some_and(|(generation, revision, _)| (*generation, *revision) == key)
        {
            return;
        }
        let config = self.controller.config();
        self.observation = self.controller.snapshot().and_then(|snapshot| {
            StudyObservation::from_snapshot(
                config.problem.name(),
                format!(
                    "{} · {} · seed {}",
                    config.sampler.label(),
                    config.scheduler.label(),
                    config.seed
                ),
                snapshot,
            )
            .ok()
            .map(|observation| (key.0, key.1, observation))
        });
    }

    /// Builds the function's heatmap texture and contours once per function.
    fn refresh_function_map(&mut self, ctx: &egui::Context) {
        let problem = &self.controller.config().problem;
        if self
            .function_map
            .as_ref()
            .is_some_and(|map| &map.problem == problem)
        {
            return;
        }
        self.function_map = heatmap::shaded(problem, heatmap::GRID).map(|shaded| {
            let range = shaded.field.range();
            let raster = shaded.field.colorize(range.0, range.1, Ramp::Value);
            let texture = upload(ctx, "function-map", &raster);
            let contours = shaded
                .field
                .contours(&heatmap::contour_levels(range.0, range.1));
            FunctionMap {
                problem: problem.clone(),
                texture,
                shaded,
                range,
                contours,
            }
        });
    }

    /// Keeps the model map in step with the run: starts a job when the run
    /// has new completed trials (or a new map or generation), computes rows
    /// within the time slice, and swaps the finished picture in. Returns
    /// whether more work is pending.
    fn refresh_model(&mut self, ctx: &egui::Context, clock: &dyn Fn() -> f64) -> bool {
        let map = self.view.map;
        let completed = self
            .controller
            .records()
            .iter()
            .filter(|record| record.outcome == TrialOutcome::Complete)
            .count();
        let want: ModelKey = (self.controller.generation(), completed, map);
        let state = &mut self.model;
        // A new run or map makes the old picture wrong, not just stale.
        if state
            .shown
            .is_some_and(|(generation, _, shown)| generation != want.0 || shown != map)
        {
            state.shown = None;
            state.picture = None;
        }
        if state
            .job
            .as_ref()
            .is_some_and(|((generation, _, job_map), _)| *generation != want.0 || *job_map != map)
        {
            state.job = None;
        }
        if state.shown != Some(want) && state.job.is_none() {
            if let Some(belief) = Belief::fit(&self.controller) {
                let size = if belief.points() > 128 { 48 } else { 64 };
                state.job = Some((
                    want,
                    ModelJob {
                        belief,
                        size,
                        values: Vec::with_capacity(size * size),
                    },
                ));
            } else {
                state.shown = Some(want);
                state.picture = None;
            }
        }
        let start = clock();
        if let Some((key, job)) = &mut state.job {
            while job.values.len() < job.size * job.size {
                let row = job.values.len() / job.size;
                let belief = &job.belief;
                job.values
                    .extend(Field::row(job.size, row, |unit| belief.sample(map, unit)));
                if clock() - start >= MODEL_SLICE {
                    break;
                }
            }
            if job.values.len() == job.size * job.size {
                let key = *key;
                let Some((_, job)) = state.job.take() else {
                    return false;
                };
                let function_range = self.function_map.as_ref().map(|f| f.range);
                state.picture = Some(picture(
                    ctx,
                    &self.controller.config().problem,
                    map,
                    job,
                    function_range,
                ));
                state.shown = Some(key);
            }
        }
        state.job.is_some() || state.shown != Some(want)
    }

    /// The function panel: heatmap, trials, overlays, brush and hover.
    /// Returns whether an animation wants another frame.
    fn show_function(&mut self, ui: &egui::Ui, area: Rect, plot: Rect, palette: Colors) -> bool {
        let drawing = self.drawing();
        let sense = if drawing.is_some() {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        };
        let response = ui.interact(plot, ui.id().with("atune-function-map"), sense);
        if let Some(kind) = drawing {
            self.take_brush_input(ui, &response, plot, kind);
        } else {
            self.stroke.clear();
        }
        let painter = ui.painter_at(area);
        let problem = self.controller.config().problem.clone();
        let subtitle = match drawing {
            Some(BrushKind::Valley) => "click or drag to dig a valley".to_owned(),
            Some(BrushKind::Hill) => "click or drag to raise a hill".to_owned(),
            None => self.function_map.as_ref().map_or_else(String::new, |map| {
                format!(
                    "darker is lower · {} to {}",
                    compact(map.shaded.min_value),
                    compact(map.shaded.max_value)
                )
            }),
        };
        titles(
            &painter,
            area,
            plot,
            &format!("{}: f(x, y)", problem.label()),
            &subtitle,
            palette,
        );
        if let Some(map) = &self.function_map {
            painter.image(map.texture.id(), plot, UNIT_UV, Color32::WHITE);
            if self.view.contours {
                paint_contours(&painter, plot, &map.contours, palette.contour);
            }
        }
        frame_and_axes(&painter, plot, &problem, palette);
        colorbar(&painter, plot, Ramp::Value);
        let to_screen = screen_mapper(&problem, plot);
        for minimizer in problem.minimizers() {
            if let Some(centre) = to_screen(minimizer) {
                cross(&painter, centre, 6.0, Stroke::new(1.5, Color32::WHITE));
            }
        }
        if let Some(distribution) = self.controller.cmaes_distribution() {
            paint_distribution(&painter.with_clip_rect(plot), plot, &distribution);
        }
        let records = self.controller.records();
        paint_trials(&painter, records, &to_screen, true);
        if let Some(good) = belief::tpe_good(&self.controller) {
            for record in records.iter().filter(|r| good.contains(&r.number)) {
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
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "an animation fraction in [0, 1]"
                )]
                let grow = (1.0 - (since / 0.35).min(1.0)) as f32;
                5.0 + 6.0 * grow
            };
            painter.circle_stroke(at, radius, Stroke::new(2.0, NEWEST));
        }
        if let Some(kind) = drawing {
            self.paint_brush(ui, &painter, plot, kind, &to_screen);
        } else if !response.dragged() {
            let reading = response
                .hover_pos()
                .map(|pointer| self.function_reading(&problem, plot, pointer));
            if let Some(lines) = reading {
                response.on_hover_ui_at_pointer(|ui| tooltip(ui, &lines));
            }
        }
        animating
    }

    /// What the function tooltip says at `pointer`: the nearest trial within
    /// reach, else the function's value there.
    fn function_reading(&self, problem: &Problem, plot: Rect, pointer: Pos2) -> Vec<String> {
        if let Some(record) = nearest(self.controller.records(), problem, plot, pointer) {
            return trial_lines(problem, record);
        }
        let Some([x, y]) = pointer_params(problem, plot, pointer) else {
            return Vec::new();
        };
        vec![
            format!("x = {x:.3}, y = {y:.3}"),
            format!("f(x, y) = {}", compact(problem.evaluate(&[x, y]))),
        ]
    }

    /// The model panel: the model map, its markers, the completed trials,
    /// and a hover reading of the prediction against the function.
    fn show_model(&mut self, ui: &egui::Ui, area: Rect, plot: Rect, palette: Colors) {
        let painter = ui.painter_at(area);
        let problem = self.controller.config().problem.clone();
        let map = self.view.map;
        let ready = self
            .model
            .shown
            .is_some_and(|(g, _, m)| g == self.controller.generation() && m == map);
        let subtitle = match &self.model.picture {
            Some(picture) => {
                let whose = if self.controller.config().sampler == SamplerChoice::GpEi {
                    "GP-EI's model"
                } else {
                    "a GP"
                };
                format!(
                    "{whose} · {} trials · {}",
                    picture.belief.points(),
                    map.reading()
                )
            }
            None if ready => format!("appears after {} completed trials", belief::MIN_POINTS),
            None => "fitting…".to_owned(),
        };
        titles(&painter, area, plot, map.title(), &subtitle, palette);
        let ramp = match map {
            ModelMap::Deviation => Ramp::Deviation,
            ModelMap::Improvement => Ramp::Improvement,
            ModelMap::Mean | ModelMap::Off => Ramp::Value,
        };
        if let Some(picture) = &self.model.picture {
            painter.image(picture.texture.id(), plot, UNIT_UV, Color32::WHITE);
            if self.view.contours {
                paint_contours(&painter, plot, &picture.contours, palette.contour);
            }
        } else {
            painter.rect_filled(plot, 0.0, palette.empty);
        }
        frame_and_axes(&painter, plot, &problem, palette);
        colorbar(&painter, plot, ramp);
        let to_screen = screen_mapper(&problem, plot);
        let records = self.controller.records();
        paint_trials(&painter, records, &to_screen, false);
        if let Some(at) = self.controller.best().and_then(|b| to_screen(&b.params)) {
            painter.circle_stroke(at, 7.5, Stroke::new(2.5, BEST));
        }
        if let Some(marker) = self.model.picture.as_ref().and_then(|p| p.marker) {
            let at = unit_to_screen(plot, marker[0], marker[1]);
            diamond(&painter, at, 7.0);
        }
        let response = ui.interact(plot, ui.id().with("atune-model-map"), Sense::hover());
        let reading = response.hover_pos().and_then(|pointer| {
            let picture = self.model.picture.as_ref()?;
            if let Some(record) = nearest(records, &problem, plot, pointer) {
                let mut lines = trial_lines(&problem, record);
                let unit = heatmap::unit_point(&problem, &record.params)?;
                let (mean, sd) = picture.belief.predict(unit);
                lines.push(format!("model: {} ± {}", compact(mean), compact(sd)));
                return Some(lines);
            }
            let [x, y] = pointer_params(&problem, plot, pointer)?;
            let unit = heatmap::unit_point(&problem, &[x, y])?;
            let (mean, sd) = picture.belief.predict(unit);
            Some(vec![
                format!("x = {x:.3}, y = {y:.3}"),
                format!("model: {} ± {}", compact(mean), compact(sd)),
                format!("f(x, y) = {}", compact(problem.evaluate(&[x, y]))),
            ])
        });
        if let Some(lines) = reading {
            response.on_hover_ui_at_pointer(|ui| tooltip(ui, &lines));
        }
    }

    /// The chart panel. Returns its area.
    fn show_chart(&self, ui: &egui::Ui, area: Rect, palette: Colors) -> Option<Rect> {
        if area.width() < 60.0 || area.height() < 60.0 {
            return None;
        }
        let painter = ui.painter_at(area);
        let config = self.controller.config();
        let problem = &config.problem;
        // CARBS minimizes value and cost together, so its study has two
        // objectives and no single best-so-far line.
        let pareto = config.sampler.has_cost();
        let reference = if problem.optimum_is_known() {
            "the global minimum"
        } else {
            "the grid's lowest value"
        };
        let (title, subtitle) = match self.view.chart {
            ChartKind::Values if pareto => (
                "Value against cost".to_owned(),
                "objective 1 = value, objective 2 = cost; highlighted = Pareto front".to_owned(),
            ),
            ChartKind::Values => (
                "Value per trial".to_owned(),
                "dots = trial values; line = best so far".to_owned(),
            ),
            ChartKind::Gap => (
                "Gap to the minimum".to_owned(),
                format!("value − {reference}, log scale; line = best so far"),
            ),
            ChartKind::Params => (
                "Where each trial looked".to_owned(),
                "x and y per trial; dashed = the minimizers' coordinates".to_owned(),
            ),
        };
        painter.text(
            pos2(area.left() + 4.0, area.top() + 2.0),
            Align2::LEFT_TOP,
            title,
            FontId::proportional(14.0),
            palette.text,
        );
        painter.text(
            pos2(area.left() + 4.0, area.top() + 19.0),
            Align2::LEFT_TOP,
            subtitle,
            FontId::proportional(11.0),
            palette.weak,
        );
        let chart = Rect::from_min_max(pos2(area.left(), area.top() + TITLE_HEIGHT), area.max);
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
            (ChartKind::Values, Some((_, _, observation))) if pareto => {
                observation.paint_pareto(ui, chart);
            }
            (ChartKind::Values, Some((_, _, observation))) => {
                observation.paint_history(ui, chart);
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

    /// Collects a stroke over the heatmap: a click adds one term, a drag one
    /// per brush radius travelled, and releasing applies them.
    fn take_brush_input(
        &mut self,
        ui: &egui::Ui,
        response: &Response,
        plot: Rect,
        kind: BrushKind,
    ) {
        if response.hovered() || response.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        let problem = self.controller.config().problem.clone();
        let to_params = |pos: Pos2| pointer_params(&problem, plot, pos);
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

    fn finish_stroke(&mut self, kind: BrushKind) {
        let points = core::mem::take(&mut self.stroke);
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
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a brush radius in screen points fits f32"
    )]
    fn paint_brush(
        &self,
        ui: &egui::Ui,
        painter: &Painter,
        plot: Rect,
        kind: BrushKind,
        to_screen: &dyn Fn(&[f64]) -> Option<Pos2>,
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

/// The texture coordinates of a whole image.
const fn full_uv() -> Rect {
    Rect {
        min: pos2(0.0, 0.0),
        max: pos2(1.0, 1.0),
    }
}

const UNIT_UV: Rect = full_uv();
/// The lowest completed value's ring.
const BEST: Color32 = Color32::from_rgb(0xff, 0x5a, 0x36);
/// The newest trial's ring, and the valley brush.
const NEWEST: Color32 = Color32::from_rgb(0x36, 0xd6, 0xff);
/// CMA-ES's search distribution.
const CMAES: Color32 = Color32::from_rgb(0xff, 0x7a, 0xd9);
/// TPE's good trials.
const TPE_GOOD: Color32 = Color32::from_rgb(0xff, 0xd2, 0x3f);

/// The height of a panel's title and subtitle.
const TITLE_HEIGHT: f32 = 36.0;
/// A map panel's margins around its square plot: tick labels on the left
/// and below, the color bar on the right.
const MAP_LEFT: f32 = 32.0;
const MAP_RIGHT: f32 = 22.0;
const MAP_BOTTOM: f32 = 22.0;
/// The space between panels.
const GAP: f32 = 12.0;
/// The smallest chart beside the maps, and below them.
const CHART_MIN_WIDTH: f32 = 300.0;
const CHART_MIN_HEIGHT: f32 = 200.0;

/// The canvas theme's colors.
#[derive(Debug, Clone, Copy)]
struct Colors {
    text: Color32,
    weak: Color32,
    grid: Color32,
    point: Color32,
    line: Color32,
    reference: Color32,
    contour: Color32,
    empty: Color32,
}

fn palette(dark: bool) -> Colors {
    if dark {
        Colors {
            text: Color32::from_rgb(0xe6, 0xe7, 0xea),
            weak: Color32::from_rgb(0xa2, 0xa7, 0xb3),
            grid: Color32::from_rgb(0x34, 0x38, 0x43),
            point: Color32::from_rgb(0x9a, 0x9f, 0xab),
            line: Color32::from_rgb(0x4e, 0x9a, 0xf1),
            reference: Color32::from_rgb(0xc8, 0xcb, 0xd2),
            contour: Color32::from_black_alpha(90),
            empty: Color32::from_rgb(0x20, 0x23, 0x2b),
        }
    } else {
        Colors {
            text: Color32::from_rgb(0x1b, 0x1d, 0x22),
            weak: Color32::from_rgb(0x5a, 0x5f, 0x6b),
            grid: Color32::from_rgb(0xd4, 0xd6, 0xdc),
            point: Color32::from_rgb(0x7a, 0x80, 0x8c),
            line: Color32::from_rgb(0x1f, 0x6f, 0xd1),
            reference: Color32::from_rgb(0x5a, 0x5f, 0x6b),
            contour: Color32::from_black_alpha(80),
            empty: Color32::from_rgb(0xec, 0xed, 0xf1),
        }
    }
}

/// The canvas's panels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Panels {
    /// The function heatmap's area.
    pub function: Rect,
    /// The model map's area, when it is on.
    pub model: Option<Rect>,
    /// The chart's area.
    pub chart: Rect,
}

/// Lays the panels out: the maps and the chart in one row when the canvas is
/// wide enough for full-height maps (or nearly), else the maps above the
/// chart, side by side when two fit at a readable size.
#[must_use]
pub fn layout(rect: Rect, model: bool) -> Panels {
    let maps = if model { 2.0 } else { 1.0 };
    let extra_width = MAP_LEFT + MAP_RIGHT;
    let extra_height = TITLE_HEIGHT + MAP_BOTTOM;
    let full = rect.height() - extra_height + extra_width;
    let room = (rect.width() - CHART_MIN_WIDTH - GAP * maps) / maps;
    let width = full.min(room);
    if width >= 0.75 * full && width >= 200.0 {
        let function = Rect::from_min_size(rect.min, vec2(width, rect.height()));
        let model = model.then(|| {
            Rect::from_min_size(
                pos2(function.right() + GAP, rect.top()),
                vec2(width, rect.height()),
            )
        });
        let left = model.unwrap_or(function).right() + GAP;
        return Panels {
            function,
            model,
            chart: Rect::from_min_max(pos2(left, rect.top()), rect.max),
        };
    }
    let side_by_side = model && (rect.width() - GAP) / 2.0 >= 260.0;
    let (per_row, rows) = match (model, side_by_side) {
        (true, true) => (2.0, 1.0),
        (true, false) => (1.0, 2.0),
        (false, _) => (1.0, 1.0),
    };
    let width = (rect.width() - GAP * (per_row - 1.0)) / per_row;
    let height = (width - extra_width + extra_height)
        .min((rect.height() - CHART_MIN_HEIGHT - GAP * rows) / rows)
        .max(0.0);
    let function = Rect::from_min_size(rect.min, vec2(width, height));
    let model = model.then(|| {
        if side_by_side {
            Rect::from_min_size(
                pos2(function.right() + GAP, rect.top()),
                vec2(width, height),
            )
        } else {
            Rect::from_min_size(
                pos2(rect.left(), function.bottom() + GAP),
                vec2(width, height),
            )
        }
    });
    let top = model.unwrap_or(function).bottom() + GAP;
    Panels {
        function,
        model,
        chart: Rect::from_min_max(pos2(rect.left(), top.min(rect.bottom())), rect.max),
    }
}

/// A map panel's square plot, centred between its margins, or `None` when
/// the panel is too small to draw it.
fn map_plot(area: Rect) -> Option<Rect> {
    let room = area.width() - MAP_LEFT - MAP_RIGHT;
    let side = room.min(area.height() - TITLE_HEIGHT - MAP_BOTTOM);
    (side >= 60.0).then(|| {
        Rect::from_min_size(
            pos2(
                area.left() + MAP_LEFT + (room - side) / 2.0,
                area.top() + TITLE_HEIGHT,
            ),
            vec2(side, side),
        )
    })
}

/// CMA-ES's search distribution: its mean, and the ellipses one (solid) and
/// two (dashed) standard deviations around it.
fn paint_distribution(painter: &Painter, plot: Rect, distribution: &SearchDistribution) {
    let unit = |[u, v]: [f64; 2]| unit_to_screen(plot, u, v);
    for (sigmas, dashed) in [(1.0, false), (2.0, true)] {
        let points: Vec<Pos2> = belief::ellipse(distribution, sigmas, 72)
            .into_iter()
            .map(unit)
            .collect();
        let stroke = Stroke::new(1.5, CMAES);
        if dashed {
            painter.extend(Shape::dashed_line(&points, stroke, 6.0, 4.0));
        } else {
            painter.add(Shape::line(points, stroke));
        }
    }
    painter.circle_filled(unit(distribution.mean), 3.5, CMAES);
}

/// Builds the finished model picture from a completed job.
fn picture(
    ctx: &egui::Context,
    problem: &Problem,
    map: ModelMap,
    job: ModelJob,
    function_range: Option<(f64, f64)>,
) -> ModelPicture {
    let field = Field {
        size: job.size,
        values: job.values,
    };
    let (raster, contours, marker) = match map {
        ModelMap::Mean | ModelMap::Off => {
            // Shade the prediction as the function is shaded, on the
            // function's own range, so equal colors mean equal values.
            let shaded = Field {
                size: field.size,
                values: field.values.iter().map(|v| problem.shade(*v)).collect(),
            };
            let (low, high) = function_range.unwrap_or_else(|| shaded.range());
            (
                shaded.colorize(low, high, Ramp::Value),
                shaded.contours(&heatmap::contour_levels(low, high)),
                field.argmin(),
            )
        }
        ModelMap::Deviation => {
            let (_, high) = field.range();
            (field.colorize(0.0, high, Ramp::Deviation), Vec::new(), None)
        }
        ModelMap::Improvement => {
            // The log scale spans many orders of magnitude; show the top
            // twelve (e¹² ≈ 160 000) and clamp the rest to dark.
            let (low, high) = field.range();
            (
                field.colorize(low.max(high - 12.0), high, Ramp::Improvement),
                Vec::new(),
                field.argmax(),
            )
        }
    };
    ModelPicture {
        belief: job.belief,
        texture: upload(ctx, "model-map", &raster),
        contours,
        marker,
    }
}

fn upload(ctx: &egui::Context, name: &str, raster: &heatmap::Raster) -> TextureHandle {
    let rgba: Vec<u8> = raster
        .pixels
        .iter()
        .flat_map(|[r, g, b]| [*r, *g, *b, 255])
        .collect();
    let image = egui::ColorImage::from_rgba_unmultiplied([raster.size, raster.size], &rgba);
    ctx.load_texture(name, image, egui::TextureOptions::LINEAR)
}

/// A panel's title and subtitle above its plot.
fn titles(painter: &Painter, area: Rect, plot: Rect, title: &str, subtitle: &str, palette: Colors) {
    let left = plot.left().min(area.left() + MAP_LEFT);
    painter.text(
        pos2(left, area.top() + 2.0),
        Align2::LEFT_TOP,
        title,
        FontId::proportional(14.0),
        palette.text,
    );
    painter.text(
        pos2(left, area.top() + 19.0),
        Align2::LEFT_TOP,
        subtitle,
        FontId::proportional(11.0),
        palette.weak,
    );
}

/// The plot's frame, tick labels at both ends and the centre of each axis,
/// and the axis names.
fn frame_and_axes(painter: &Painter, plot: Rect, problem: &Problem, palette: Colors) {
    painter.rect_stroke(
        plot,
        0.0,
        Stroke::new(1.0, palette.weak),
        egui::StrokeKind::Outside,
    );
    let small = FontId::proportional(11.0);
    if let [bx, by] = problem.bounds() {
        for (t, text, align) in [
            (0.0, format!("{}", bx.low), Align2::LEFT_TOP),
            (0.5, tick(bx.low, bx.high), Align2::CENTER_TOP),
            (1.0, format!("{}", bx.high), Align2::RIGHT_TOP),
        ] {
            let x = plot.left() + plot.width() * t;
            painter.text(
                pos2(x, plot.bottom() + 4.0),
                align,
                text,
                small.clone(),
                palette.weak,
            );
        }
        for (t, text, align) in [
            (0.0, format!("{}", by.low), Align2::RIGHT_BOTTOM),
            (0.5, tick(by.low, by.high), Align2::RIGHT_CENTER),
            (1.0, format!("{}", by.high), Align2::RIGHT_TOP),
        ] {
            let y = plot.bottom() - plot.height() * t;
            painter.text(
                pos2(plot.left() - 4.0, y),
                align,
                text,
                small.clone(),
                palette.weak,
            );
        }
        painter.text(
            pos2(plot.center().x + 14.0, plot.bottom() + 4.0),
            Align2::LEFT_TOP,
            "x",
            small.clone(),
            palette.text,
        );
        painter.text(
            pos2(plot.left() - 4.0, plot.center().y - 14.0),
            Align2::RIGHT_CENTER,
            "y",
            small,
            palette.text,
        );
    }
}

/// A vertical color bar right of the plot, dark at the bottom.
#[allow(clippy::cast_precision_loss, reason = "a few dozen bands")]
fn colorbar(painter: &Painter, plot: Rect, ramp: Ramp) {
    const BANDS: usize = 48;
    let bar = Rect::from_min_max(
        pos2(plot.right() + 8.0, plot.top()),
        pos2(plot.right() + 16.0, plot.bottom()),
    );
    let band = bar.height() / BANDS as f32;
    for index in 0..BANDS {
        let [r, g, b] = ramp.color((index as f64 + 0.5) / BANDS as f64);
        let bottom = bar.bottom() - band * index as f32;
        painter.rect_filled(
            Rect::from_min_max(
                pos2(bar.left(), bottom - band - 0.5),
                pos2(bar.right(), bottom),
            ),
            0.0,
            Color32::from_rgb(r, g, b),
        );
    }
}

fn paint_contours(painter: &Painter, plot: Rect, segments: &[[[f64; 2]; 2]], color: Color32) {
    let stroke = Stroke::new(1.0, color);
    let shapes = segments.iter().map(|[a, b]| {
        Shape::line_segment(
            [
                unit_to_screen(plot, a[0], a[1]),
                unit_to_screen(plot, b[0], b[1]),
            ],
            stroke,
        )
    });
    painter.extend(shapes);
}

/// The trials as dots: completed ones filled (older ones fainter when `age`
/// is set), pruned and paused ones hollow, since their value is a partial
/// training report, not f(x, y).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "an alpha in [110, 255] from trial positions"
)]
fn paint_trials(
    painter: &Painter,
    records: &[TrialRecord],
    to_screen: &dyn Fn(&[f64]) -> Option<Pos2>,
    age: bool,
) {
    let outline = Stroke::new(1.0, Color32::from_rgb(0x10, 0x10, 0x10));
    let stopped = Stroke::new(1.5, Color32::from_rgba_unmultiplied(0xff, 0xff, 0xff, 200));
    let last = records.len().saturating_sub(1).max(1) as f32;
    for (index, record) in records.iter().enumerate() {
        let Some(at) = to_screen(&record.params) else {
            continue;
        };
        if record.outcome == TrialOutcome::Complete {
            let alpha = if age {
                110.0 + 145.0 * (index as f32 / last)
            } else {
                230.0
            };
            let fill = Color32::from_rgba_unmultiplied(0xff, 0xff, 0xff, alpha.round() as u8);
            painter.circle(at, 3.0, fill, outline);
        } else {
            painter.circle_stroke(at, 3.0, stopped);
        }
    }
}

fn screen_mapper(problem: &Problem, plot: Rect) -> impl Fn(&[f64]) -> Option<Pos2> {
    let problem = problem.clone();
    move |params: &[f64]| {
        heatmap::unit_point(&problem, params).map(|[u, v]| unit_to_screen(plot, u, v))
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "unit-square coordinates fit f32 screen space"
)]
fn unit_to_screen(plot: Rect, u: f64, v: f64) -> Pos2 {
    pos2(
        plot.left() + plot.width() * u as f32,
        plot.bottom() - plot.height() * v as f32,
    )
}

/// The parameter point under a screen position, clamped into the box.
fn pointer_params(problem: &Problem, plot: Rect, pos: Pos2) -> Option<[f64; 2]> {
    heatmap::param_point(
        problem,
        [
            f64::from((pos.x - plot.left()) / plot.width()),
            f64::from((plot.bottom() - pos.y) / plot.height()),
        ],
    )
}

/// The newest trial within 8 points of `pointer`, nearest first.
fn nearest<'a>(
    records: &'a [TrialRecord],
    problem: &Problem,
    plot: Rect,
    pointer: Pos2,
) -> Option<&'a TrialRecord> {
    let to_screen = screen_mapper(problem, plot);
    records
        .iter()
        .rev()
        .filter_map(|record| {
            let distance = to_screen(&record.params)?.distance(pointer);
            (distance <= 8.0).then_some((distance, record))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, record)| record)
}

fn trial_lines(problem: &Problem, record: &TrialRecord) -> Vec<String> {
    let at = problem
        .bounds()
        .iter()
        .zip(&record.params)
        .map(|(bound, value)| format!("{} = {value:.4}", bound.name))
        .collect::<Vec<_>>()
        .join(", ");
    vec![
        format!("Trial {} · {}", record.number, record.outcome_text()),
        at,
        format!("value = {:.4}", record.value),
    ]
}

fn tooltip(ui: &mut egui::Ui, lines: &[String]) {
    for line in lines {
        ui.label(egui::RichText::new(line).size(12.0));
    }
}

fn cross(painter: &Painter, centre: Pos2, arm: f32, stroke: Stroke) {
    painter.line_segment([centre - vec2(arm, 0.0), centre + vec2(arm, 0.0)], stroke);
    painter.line_segment([centre - vec2(0.0, arm), centre + vec2(0.0, arm)], stroke);
}

/// A diamond outlined in black and white, legible on every ramp.
fn diamond(painter: &Painter, centre: Pos2, radius: f32) {
    let points = vec![
        centre + vec2(0.0, -radius),
        centre + vec2(radius, 0.0),
        centre + vec2(0.0, radius),
        centre + vec2(-radius, 0.0),
    ];
    painter.add(Shape::closed_line(
        points.clone(),
        Stroke::new(4.0, Color32::BLACK),
    ));
    painter.add(Shape::closed_line(points, Stroke::new(2.0, Color32::WHITE)));
}

/// A value to three significant digits (every integer digit from 100 up), in
/// scientific notation when very large or small.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "a decimal exponent of a finite f64"
)]
pub fn compact(value: f64) -> String {
    if !value.is_finite() {
        return format!("{value}");
    }
    if value == 0.0 {
        return "0".to_owned();
    }
    let magnitude = value.abs();
    if !(1e-3..1e5).contains(&magnitude) {
        return format!("{value:.2e}");
    }
    let decimals = (2 - magnitude.log10().floor() as i32).max(0);
    let text = format!("{value:.*}", usize::try_from(decimals).unwrap_or(0));
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

/// The midpoint tick label of an axis from `low` to `high`.
fn tick(low: f64, high: f64) -> String {
    format!("{}", f64::midpoint(low, high))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};

    use super::{Pace, Session, View, compact, layout, tick};
    use crate::belief::ModelMap;
    use crate::chart::ChartKind;
    use crate::controller::{Controller, RunConfig, SamplerChoice, SchedulerChoice, Status};
    use crate::landscape::{BrushKind, BrushSize, Landscape};
    use crate::problem::Problem;

    fn session_of(config: RunConfig, pace: Pace) -> Session {
        Session::new(Controller::new(config).unwrap(), pace, false)
    }

    fn session(pace: Pace) -> Session {
        session_of(
            RunConfig::demo(
                Problem::Rastrigin,
                SamplerChoice::Cmaes,
                SchedulerChoice::None,
            ),
            pace,
        )
    }

    fn render(s: &mut Session, size: egui::Vec2) -> usize {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), size)),
            ..Default::default()
        };
        Context::default()
            .run_ui(input, |ui| {
                s.show(ui);
            })
            .shapes
            .len()
    }

    #[test]
    fn advance_runs_at_most_one_trial_per_call_at_the_chosen_pace() {
        let mut s = session(Pace::Normal);
        assert_eq!(s.advance(0.0), None, "a ready run schedules nothing");
        assert!(s.controller.start());
        assert_eq!(s.advance(0.0), Some(0.15));
        assert_eq!(s.controller.records().len(), 1);
        // Too early: no transaction, wait for the rest of the interval.
        let wait = s.advance(0.05).unwrap();
        assert!((wait - 0.10).abs() < 1e-9);
        assert_eq!(s.controller.records().len(), 1);
        assert!(s.advance(0.2).is_some());
        assert_eq!(s.controller.records().len(), 2);

        let mut fast = session(Pace::Fast);
        assert!(fast.controller.start());
        let mut frames = 0_u32;
        while fast.advance(f64::from(frames)).is_some() {
            frames += 1;
            assert_eq!(
                fast.controller.records().len(),
                usize::try_from(frames).unwrap()
            );
        }
        assert_eq!(fast.controller.status(), &Status::Done);
        assert_eq!(fast.controller.records().len(), 64);
    }

    #[test]
    fn the_max_pace_fills_its_frame_slice_with_whole_trials() {
        let mut s = session(Pace::Max);
        assert!(s.controller.start());
        // Each clock reading advances 5 ms: the 12 ms slice takes three trials.
        let now = Cell::new(0.0);
        let clock = || {
            now.set(now.get() + 0.005);
            now.get()
        };
        assert_eq!(s.advance_timed(0.0, &clock), Some(0.0));
        assert_eq!(s.controller.records().len(), 3);
        assert_eq!(s.advance_timed(0.016, &clock), Some(0.0));
        assert_eq!(s.controller.records().len(), 6);
        // Without a clock, time stands still and one call finishes the run.
        assert_eq!(s.advance(0.032), None);
        assert_eq!(s.controller.status(), &Status::Done);
        assert_eq!(s.controller.records().len(), 64);
    }

    #[test]
    fn paces_round_trip_and_get_faster() {
        let mut last = f64::INFINITY;
        for pace in Pace::ALL {
            assert_eq!(Pace::from_slug(pace.slug()), Some(pace));
            assert!(pace.interval() <= last, "{pace:?}");
            last = pace.interval();
            assert_ne!(pace.label(), "");
        }
        assert_eq!(Pace::from_slug("warp"), None);
    }

    #[test]
    fn layouts_fit_the_canvas() {
        // A desktop canvas: two full-height maps and the chart in one row.
        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1232.0, 424.0));
        let panels = layout(rect, true);
        let model = panels.model.unwrap();
        assert!(panels.function.right() < model.left() && model.right() < panels.chart.left());
        assert!((panels.function.height() - 424.0).abs() < 1e-3);
        assert!(panels.chart.width() >= 300.0);
        // Without the model, the chart takes the rest of the row.
        let single = layout(rect, false);
        assert!(single.model.is_none() && single.chart.width() > 700.0);
        // A tablet: two maps side by side above the chart.
        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(700.0, 590.0));
        let panels = layout(rect, true);
        let model = panels.model.unwrap();
        assert!(panels.function.right() < model.left());
        assert!(model.bottom() < panels.chart.top() && panels.chart.height() >= 200.0);
        // Phones: everything stacked, nothing outside the canvas.
        for (width, height) in [(270.0, 720.0), (340.0, 860.0)] {
            let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(width, height));
            let panels = layout(rect, true);
            let model = panels.model.unwrap();
            assert!(panels.function.bottom() < model.top(), "{width}");
            assert!(model.bottom() < panels.chart.top(), "{width}");
            assert!(panels.chart.height() >= 200.0, "{width}: {panels:?}");
            for panel in [panels.function, model, panels.chart] {
                assert!(rect.contains_rect(panel), "{width}: {panel:?}");
            }
            assert!(super::map_plot(panels.function).is_some(), "{width}");
        }
    }

    #[test]
    fn the_heatmap_follows_a_problem_change() {
        let mut s = session(Pace::Fast);
        render(&mut s, vec2(1232.0, 424.0));
        let shown = |s: &Session| s.function_map.as_ref().map(|map| map.problem.clone());
        assert_eq!(shown(&s), Some(Problem::Rastrigin));
        assert!(
            s.controller
                .reconfigure(
                    Problem::Himmelblau,
                    SamplerChoice::Grid,
                    SchedulerChoice::None
                )
                .is_ok()
        );
        render(&mut s, vec2(1232.0, 424.0));
        assert_eq!(shown(&s), Some(Problem::Himmelblau));
    }

    #[test]
    fn the_model_map_follows_the_run() {
        let mut s = session_of(
            RunConfig::demo(Problem::Ackley, SamplerChoice::GpEi, SchedulerChoice::None),
            Pace::Fast,
        );
        let size = vec2(1232.0, 424.0);
        render(&mut s, size);
        assert_eq!(s.model_points(), Some(0), "no trials, no model");
        s.controller.start();
        for _ in 0..12 {
            s.controller.tick();
        }
        render(&mut s, size);
        assert_eq!(s.model_points(), Some(12));
        assert!(s.painted().model.is_some());
        // Switching the map recomputes it; turning it off removes the panel.
        s.view.map = ModelMap::Improvement;
        render(&mut s, size);
        assert_eq!(s.model_points(), Some(12));
        assert!(s.model.picture.as_ref().is_some_and(|p| p.marker.is_some()));
        s.view.map = ModelMap::Off;
        render(&mut s, size);
        assert_eq!(s.model_points(), None);
        assert!(s.painted().model.is_none());
        // A reset drops the old run's model at once.
        s.view.map = ModelMap::Deviation;
        render(&mut s, size);
        assert_eq!(s.model_points(), Some(12));
        assert!(s.controller.reset().is_ok());
        render(&mut s, size);
        assert_eq!(s.model_points(), Some(0));
    }

    #[test]
    fn a_slow_model_map_is_computed_a_slice_per_frame() {
        let mut s = session(Pace::Fast);
        s.controller.start();
        for _ in 0..20 {
            s.controller.tick();
        }
        let ctx = Context::default();
        // A clock that jumps a second per reading: one row per frame.
        let now = Cell::new(0.0);
        let clock = || {
            now.set(now.get() + 1.0);
            now.get()
        };
        let mut frames = 0;
        loop {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(1232.0, 424.0))),
                ..Default::default()
            };
            let mut busy = false;
            let _ = ctx.run_ui(input, |ui| busy = s.show_timed(ui, &clock));
            frames += 1;
            if !busy {
                break;
            }
            assert_eq!(s.model_points(), None, "frame {frames}: shown before done");
            assert!(frames < 100, "the job never finished");
        }
        assert_eq!(frames, 64, "one row of the 64 × 64 map per frame");
        assert_eq!(s.model_points(), Some(20));
    }

    /// Feeds pointer events to a session frame by frame on a 1000 × 480
    /// canvas.
    struct Pointer {
        ctx: Context,
        screen: Rect,
        time: f64,
    }

    impl Pointer {
        fn new() -> Self {
            Self {
                ctx: Context::default(),
                screen: Rect::from_min_size(pos2(0.0, 0.0), vec2(1000.0, 480.0)),
                time: 0.0,
            }
        }

        fn frame(&mut self, s: &mut Session, events: Vec<Event>) {
            self.time += 0.05;
            let input = RawInput {
                screen_rect: Some(self.screen),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            let _ = self.ctx.run_ui(input, |ui| {
                s.show(ui);
            });
        }

        fn button(pos: Pos2, pressed: bool) -> Event {
            Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }
        }

        fn click(&mut self, s: &mut Session, at: Pos2) {
            self.frame(s, vec![Event::PointerMoved(at)]);
            self.frame(s, vec![Self::button(at, true)]);
            self.frame(s, vec![Self::button(at, false)]);
        }

        fn drag(&mut self, s: &mut Session, from: Pos2, to: Pos2) {
            self.frame(s, vec![Event::PointerMoved(from)]);
            self.frame(s, vec![Self::button(from, true)]);
            for step in 1..=20_u8 {
                let at = from + (to - from) * (f32::from(step) / 20.0);
                self.frame(s, vec![Event::PointerMoved(at)]);
            }
            self.frame(s, vec![Self::button(to, false)]);
        }
    }

    fn custom_session() -> Session {
        session_of(
            RunConfig::demo(
                Problem::custom(Landscape::default_landscape()),
                SamplerChoice::Tpe,
                SchedulerChoice::None,
            ),
            Pace::Fast,
        )
    }

    fn terms(s: &Session) -> usize {
        s.custom().source().matches("exp(").count()
    }

    #[test]
    fn the_brush_draws_into_the_custom_function() {
        let mut pointer = Pointer::new();
        let mut s = custom_session();
        pointer.frame(&mut s, vec![]);
        let plot = s.painted().function.expect("the canvas fits a plot");

        // Drawing is off by default: a click changes nothing.
        pointer.click(&mut s, plot.center());
        assert_eq!(terms(&s), 1);
        assert_eq!(s.edits(), 0);

        // A click with the valley brush digs one valley where it lands and
        // restarts the run on the new function.
        s.brush.kind = Some(BrushKind::Valley);
        assert!(s.controller.start() && s.controller.tick());
        pointer.click(&mut s, plot.center());
        assert_eq!(terms(&s), 2, "{}", s.custom().source());
        assert!(
            s.custom().source().ends_with("*exp(-(x^2 + y^2)/0.64)"),
            "{}",
            s.custom().source()
        );
        assert!(s.custom().source().contains(" - "));
        assert_eq!(s.edits(), 1);
        assert_eq!(s.controller.status(), &Status::Ready);
        assert_eq!(s.controller.records().len(), 0);
        assert_eq!(
            s.controller.config().problem.landscape(),
            Some(s.custom()),
            "the run uses the drawn function"
        );

        // A drag across the plot adds one term per brush radius travelled.
        s.brush = super::Brush {
            kind: Some(BrushKind::Hill),
            size: BrushSize::Medium,
        };
        let from = plot.left_center() + vec2(10.0, 0.0);
        let to = plot.right_center() - vec2(10.0, 0.0);
        pointer.drag(&mut s, from, to);
        let added = terms(&s) - 2;
        assert!(
            (10..=13).contains(&added),
            "{added} terms: {}",
            s.custom().source()
        );
        assert_eq!(s.edits(), 2, "one stroke is one edit");

        // On a built-in function the brush does nothing.
        let before = s.custom().source().to_owned();
        assert!(
            s.controller
                .reconfigure(
                    Problem::Rastrigin,
                    SamplerChoice::Tpe,
                    SchedulerChoice::None
                )
                .is_ok()
        );
        pointer.click(&mut s, plot.center());
        assert_eq!(s.custom().source(), before);
        assert_eq!(s.controller.config().problem, Problem::Rastrigin);
        // Choosing the custom function again runs the drawn one.
        assert!(s.run_custom().is_ok());
        assert_eq!(s.controller.config().problem.landscape(), Some(s.custom()));
    }

    #[test]
    fn hovering_a_map_reads_it_without_changing_the_run() {
        let mut pointer = Pointer::new();
        let mut s = session(Pace::Fast);
        s.controller.start();
        for _ in 0..10 {
            s.controller.tick();
        }
        pointer.frame(&mut s, vec![]);
        let painted = *s.painted();
        let digest = s.controller.sequence_digest();
        for plot in [painted.function.unwrap(), painted.model.unwrap()] {
            for at in [plot.center(), plot.left_top() + vec2(5.0, 5.0)] {
                pointer.frame(&mut s, vec![Event::PointerMoved(at)]);
                pointer.frame(&mut s, vec![]);
            }
        }
        let problem = s.controller.config().problem.clone();
        let reading = s.function_reading(
            &problem,
            painted.function.unwrap(),
            painted.function.unwrap().center(),
        );
        assert!(
            reading.iter().any(|line| line.starts_with("f(x, y) = ")),
            "{reading:?}"
        );
        let record = &s.controller.records()[3];
        let at = super::screen_mapper(&problem, painted.function.unwrap())(&record.params).unwrap();
        let reading = s.function_reading(&problem, painted.function.unwrap(), at);
        assert!(reading[0].starts_with("Trial "), "{reading:?}");
        assert_eq!(s.controller.sequence_digest(), digest);
    }

    #[test]
    fn a_refused_stroke_leaves_a_notice_and_the_run() {
        let mut s = custom_session();
        let long = format!("{} + 0*x", "1 + ".repeat(1000));
        assert!(s.set_custom(Landscape::parse(&long).unwrap()).is_ok());
        let generation = s.controller.generation();
        // 4007 characters; five 27-character terms do not fit.
        s.stroke = vec![[0.0, 0.0]; 5];
        s.brush.kind = Some(BrushKind::Hill);
        s.finish_stroke(BrushKind::Hill);
        let notice = s.notice().expect("the stroke was refused");
        assert!(notice.contains("longer than 4096"), "{notice}");
        assert_eq!(s.controller.generation(), generation, "the run continues");
        assert_eq!(s.custom().source(), long);
        // The next accepted change clears it.
        assert!(s.set_custom(Landscape::default_landscape()).is_ok());
        assert_eq!(s.notice(), None);
    }

    #[test]
    fn a_session_adopts_the_custom_function_it_starts_with() {
        let drawn = Landscape::parse("x^2 + y").unwrap();
        let s = session_of(
            RunConfig::demo(
                Problem::custom(drawn.clone()),
                SamplerChoice::Random,
                SchedulerChoice::None,
            ),
            Pace::Fast,
        );
        assert_eq!(**s.custom(), drawn);
        assert_eq!(
            session(Pace::Fast).custom().source(),
            Landscape::default_landscape().source()
        );
    }

    #[test]
    fn midpoint_ticks_follow_the_bounds() {
        assert_eq!(tick(-5.12, 5.12), "0");
        assert_eq!(tick(-1.0, 3.0), "1");
        assert_eq!(tick(-2.0, 2.0), "0");
    }

    #[test]
    fn compact_numbers_keep_three_significant_digits() {
        assert_eq!(compact(0.0), "0");
        assert_eq!(compact(80.706), "80.7");
        assert_eq!(compact(2.5), "2.5");
        assert_eq!(compact(-0.012_345), "-0.0123");
        assert_eq!(compact(1234.6), "1235");
        assert_eq!(compact(2.0e-6), "2.00e-6");
        assert_eq!(compact(3.5e7), "3.50e7");
    }

    #[test]
    fn every_state_and_view_renders_headless() {
        let configs = [
            RunConfig::demo(
                Problem::Rastrigin,
                SamplerChoice::Cmaes,
                SchedulerChoice::None,
            ),
            RunConfig::demo(
                Problem::Himmelblau,
                SamplerChoice::Carbs,
                SchedulerChoice::Median,
            ),
            RunConfig::demo(
                Problem::Rosenbrock,
                SamplerChoice::Tpe,
                SchedulerChoice::FreezeThaw,
            ),
            RunConfig::demo(Problem::Ackley, SamplerChoice::Tpe, SchedulerChoice::None),
            RunConfig::demo(
                Problem::custom(Landscape::default_landscape()),
                SamplerChoice::GpEi,
                SchedulerChoice::Asha,
            ),
        ];
        let views = ModelMap::ALL
            .into_iter()
            .zip(ChartKind::ALL.into_iter().cycle());
        let views: Vec<View> = views
            .map(|(map, chart)| View {
                map,
                chart,
                contours: map != ModelMap::Deviation,
            })
            .collect();
        for (size, config) in [
            vec2(1232.0, 424.0),
            vec2(700.0, 590.0),
            vec2(270.0, 720.0),
            vec2(340.0, 860.0),
        ]
        .into_iter()
        .flat_map(|size| configs.clone().map(|config| (size, config)))
        {
            let key = config.key();
            let mut s = session_of(config, Pace::Fast);
            for trials in [0, 1, 64] {
                if trials > 0 {
                    s.controller.start();
                    while s.controller.records().len() < trials && s.controller.tick() {}
                }
                for view in &views {
                    s.view = *view;
                    let shapes = render(&mut s, size);
                    assert!(shapes > 5, "{size:?} {key} {view:?} at {trials} trials");
                    assert!(s.painted().function.is_some(), "{size:?} {key}");
                    assert_eq!(
                        s.painted().model.is_some(),
                        view.map != ModelMap::Off,
                        "{size:?} {key} {view:?}"
                    );
                }
            }
        }
    }
}
