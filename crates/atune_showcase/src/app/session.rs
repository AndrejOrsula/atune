use std::sync::{Arc, OnceLock};

use atune_gui::StudyObservation;
use egui::{Color32, Rect, Sense, TextureHandle, Theme};

use super::ModelKey;
use crate::belief::{Belief, ModelMap, Prediction};
use crate::cartpole;
use crate::chart::ChartKind;
use crate::controller::{Controller, Status};
use crate::heatmap::{Sampling, Shaded};
use crate::landscape::{BrushKind, BrushSize, Landscape};
use crate::model_job::ModelService;
use crate::problem::Problem;
use core::fmt;
use core::fmt::{Debug, Formatter};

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

/// The time a frame may spend sampling a learner's heatmap, in seconds.
pub const LANDSCAPE_SLICE: f64 = 0.008;

/// How many binomial blur passes a learner's contour lines are traced on
/// ([`heatmap::Field::smoothed`](crate::heatmap::Field::smoothed)); the
/// heatmap's colors stay the raw cells.
pub const LEARNER_SMOOTHING: usize = 2;

/// How many simulation steps the policy panel replays per second of real
/// time: the environment's own rate, one step per 0.02 s.
pub const POLICY_RATE: f64 = 50.0;

/// How long the policy panel holds the last step before looping, in seconds.
pub const POLICY_HOLD: f64 = 1.0;

/// The learner's heatmap, once sampled: the same fixed-seed training at
/// every cell for the whole process, so switching back to `CartPole` (or
/// opening a new run of it) does not train the grid again. `CartPole` is the
/// only learner problem.
pub(in crate::app) static LEARNER_LANDSCAPE: OnceLock<Shaded> = OnceLock::new();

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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Painted {
    /// The function heatmap's square.
    pub function: Option<Rect>,
    /// The model map's square.
    pub model: Option<Rect>,
    /// The chart's area.
    pub chart: Option<Rect>,
    /// The policy animation's area, for a learner problem.
    pub policy: Option<Rect>,
}

/// The function heatmap, built once per function.
pub(in crate::app) struct FunctionMap {
    pub(in crate::app) problem: Problem,
    pub(in crate::app) texture: TextureHandle,
    /// The lowest raw value sampled.
    pub(in crate::app) min_value: f64,
    /// The highest raw value sampled.
    pub(in crate::app) max_value: f64,
    pub(in crate::app) range: (f64, f64),
    pub(in crate::app) contours: Vec<[[f64; 2]; 2]>,
}

/// A finished model map and the model it shows.
pub(in crate::app) struct ModelPicture {
    pub(in crate::app) belief: Option<Belief>,
    pub(in crate::app) points: usize,
    pub(in crate::app) texture: TextureHandle,
    pub(in crate::app) contours: Vec<[[f64; 2]; 2]>,
    pub(in crate::app) marker: Option<[f64; 2]>,
}

/// A learner's heatmap being sampled cell by cell, and the partial picture
/// shown meanwhile (re-uploaded when cells have been added).
pub(in crate::app) struct LandscapeJob {
    pub(in crate::app) sampling: Sampling,
    pub(in crate::app) texture: Option<(usize, TextureHandle)>,
    pub(in crate::app) seconds: f64,
}

/// The best policy's replay: whose it is (generation, trial number and
/// value bits), its states from [`cartpole::replay`], and when it started.
pub(in crate::app) struct Replay {
    pub(in crate::app) key: (u64, u64, u64),
    pub(in crate::app) number: u64,
    pub(in crate::app) params: Vec<f64>,
    pub(in crate::app) states: Vec<cartpole::State>,
    pub(in crate::app) started: f64,
}

/// A model map being computed row by row.
pub(in crate::app) struct ModelJob {
    pub(in crate::app) belief: Belief,
    pub(in crate::app) size: usize,
    pub(in crate::app) values: Vec<f64>,
}

/// At most one hover query is in flight; its answer is exact for this key
/// and unit position only. Pointer changes coalesce until the next frame.
#[derive(Default)]
pub(in crate::app) struct ModelHover {
    pub(in crate::app) pending: Option<(ModelKey, [f64; 2])>,
    pub(in crate::app) answer: Option<(ModelKey, [f64; 2], Prediction)>,
    /// The prediction the tooltip last drew.
    pub(in crate::app) reading: Option<Prediction>,
}

/// The chart's observation of the run and the controller state it reflects.
pub(in crate::app) struct Observed {
    pub(in crate::app) generation: u64,
    pub(in crate::app) revision: u64,
    /// How many of the controller's records it has folded in.
    pub(in crate::app) records: usize,
    pub(in crate::app) observation: StudyObservation,
}

/// The model map: the picture shown (or `None` while too few trials have
/// completed), the run state it describes, and the job that will replace it.
#[derive(Default)]
pub(in crate::app) struct ModelState {
    pub(in crate::app) shown: Option<ModelKey>,
    pub(in crate::app) picture: Option<ModelPicture>,
    pub(in crate::app) job: Option<(ModelKey, ModelJob)>,
    pub(in crate::app) in_flight: Option<ModelKey>,
    pub(in crate::app) hover: ModelHover,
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
    pub(in crate::app) custom: Arc<Landscape>,
    pub(in crate::app) notice: Option<String>,
    pub(in crate::app) algorithm_error: Option<String>,
    pub(in crate::app) edits: u64,
    pub(in crate::app) stroke: Vec<[f64; 2]>,
    pub(in crate::app) last_step: Option<f64>,
    pub(in crate::app) observation: Option<Observed>,
    pub(in crate::app) function_map: Option<FunctionMap>,
    pub(in crate::app) landscape: Option<LandscapeJob>,
    pub(in crate::app) landscape_seconds: Option<f64>,
    pub(in crate::app) model: ModelState,
    pub(in crate::app) model_service: Option<Box<dyn ModelService>>,
    pub(in crate::app) replay: Option<Replay>,
    pub(in crate::app) painted: Painted,
}

impl Debug for Session {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("controller", &self.controller)
            .field("pace", &self.pace)
            .field("reduced_motion", &self.reduced_motion)
            .field("brush", &self.brush)
            .field("view", &self.view)
            .field("custom", &self.custom.source())
            .field("notice", &self.notice)
            .field("algorithm_error", &self.algorithm_error)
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
            .unwrap_or_else(|| Arc::new(Landscape::new()));
        Self {
            controller,
            pace,
            reduced_motion,
            brush: Brush::default(),
            view: View::default(),
            custom,
            notice: None,
            algorithm_error: None,
            edits: 0,
            stroke: Vec::new(),
            last_step: None,
            observation: None,
            function_map: None,
            landscape: None,
            landscape_seconds: None,
            model: ModelState::default(),
            model_service: None,
            replay: None,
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
        let key = self.model.shown?;
        (key.generation == self.controller.generation()
            && key.map == self.view.map
            && key.map != ModelMap::Off)
            .then(|| self.model.picture.as_ref().map_or(0, |p| p.points))
    }

    /// Injects the browser's optional off-thread model executor.
    pub fn set_model_service(&mut self, service: Box<dyn ModelService>) {
        self.model = ModelState::default();
        self.model_service = Some(service);
    }

    /// Where the model fit, raster samples and hover readings are computed.
    #[must_use]
    pub fn model_source(&self) -> &'static str {
        if self.model_service.is_some() {
            "worker"
        } else {
            "inline"
        }
    }

    /// The model's hover prediction the panel last drew: `None` while the
    /// pointer is elsewhere or the exact answer is still pending.
    #[must_use]
    pub const fn model_reading(&self) -> Option<Prediction> {
        self.model.hover.reading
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
    pub(in crate::app) fn drawing(&self) -> Option<BrushKind> {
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

    /// Paints every panel into the remaining space of `ui`, computing an
    /// inline model map (and a learner's whole heatmap) at once. A model
    /// service, when injected, still runs asynchronously. Returns
    /// whether the canvas wants another frame (an animation, or a map in
    /// progress).
    pub fn show(&mut self, ui: &mut egui::Ui) -> bool {
        self.show_timed(ui, &|| 0.0)
    }

    /// [`Self::show`], sampling a learner's heatmap only while `clock`
    /// (seconds) stays within [`LANDSCAPE_SLICE`] of the frame's start and
    /// sampling inline model rows within [`MODEL_SLICE`] after that. An
    /// injected service computes the fit and samples off-thread instead.
    pub fn show_timed(&mut self, ui: &mut egui::Ui, clock: &dyn Fn() -> f64) -> bool {
        let rect = ui.available_rect_before_wrap();
        ui.allocate_rect(rect, Sense::hover());
        let learner = self.controller.config().problem.is_learner();
        let panels = layout(rect, self.view.map != ModelMap::Off, learner);
        let palette = palette(Theme::from_dark_mode(ui.visuals().dark_mode));
        self.refresh_observation();
        let mut busy = self.refresh_function_map(ui.ctx(), clock, palette);
        if panels.model.is_some() || self.model_service.is_some() {
            busy |= self.refresh_model(ui.ctx(), clock);
        }
        let function_plot = map_plot(panels.function);
        if let Some(plot) = function_plot {
            busy |= self.show_function(ui, panels.function, plot, palette);
        }
        let model_plot = panels.model.and_then(map_plot);
        self.model.hover.reading = None;
        if let (Some(area), Some(plot)) = (panels.model, model_plot) {
            self.show_model(ui, area, plot, palette);
        }
        let chart = self.show_chart(ui, panels.chart, palette);
        let policy = panels
            .policy
            .filter(|area| area.width() >= 60.0 && area.height() >= 60.0);
        if let Some(area) = policy {
            busy |= self.show_policy(ui, area, palette);
        }
        self.painted = Painted {
            function: function_plot,
            model: model_plot,
            chart,
            policy,
        };
        busy
    }

    /// How long, by the frames' clock, this session spent sampling the
    /// learner's heatmap it finished: one fixed-seed training run per cell.
    /// `None` until it finishes one (or when the process had one cached).
    #[must_use]
    pub const fn landscape_seconds(&self) -> Option<f64> {
        self.landscape_seconds
    }

    /// The landscape still being sampled, as `(done, total)` cells, while a
    /// learner's heatmap is in progress.
    #[must_use]
    pub fn landscape_progress(&self) -> Option<(usize, usize)> {
        self.landscape
            .as_ref()
            .map(|job| (job.sampling.done(), job.sampling.total()))
    }
}

/// The texture coordinates of a whole image.
const fn full_uv() -> Rect {
    Rect {
        min: egui::pos2(0.0, 0.0),
        max: egui::pos2(1.0, 1.0),
    }
}

pub(in crate::app) const UNIT_UV: Rect = full_uv();
/// The lowest completed value's ring.
pub(in crate::app) const BEST: Color32 = Color32::from_rgb(0xff, 0x5a, 0x36);
/// The newest trial's ring, and the valley brush.
pub(in crate::app) const NEWEST: Color32 = Color32::from_rgb(0x36, 0xd6, 0xff);
/// CMA-ES's search distribution.
pub(in crate::app) const CMAES: Color32 = Color32::from_rgb(0xff, 0x7a, 0xd9);
/// TPE's good trials.
pub(in crate::app) const TPE_GOOD: Color32 = Color32::from_rgb(0xff, 0xd2, 0x3f);

/// The height of a panel's title and subtitle.
pub(in crate::app) const TITLE_HEIGHT: f32 = 36.0;
/// A map panel's margins around its square plot: tick labels on the left
/// and below, the color bar on the right.
pub(in crate::app) const MAP_LEFT: f32 = 32.0;
pub(in crate::app) const MAP_RIGHT: f32 = 22.0;
pub(in crate::app) const MAP_BOTTOM: f32 = 22.0;
/// The space between panels.
pub(in crate::app) const GAP: f32 = 12.0;
/// The smallest chart beside the maps, and below them.
const CHART_MIN_WIDTH: f32 = 300.0;
const CHART_MIN_HEIGHT: f32 = 200.0;
/// The policy panel's height: a strip across the canvas's bottom.
pub const POLICY_HEIGHT: f32 = 200.0;

/// The canvas theme's colors.
#[derive(Debug, Clone, Copy)]
pub(in crate::app) struct Colors {
    pub(in crate::app) text: Color32,
    pub(in crate::app) weak: Color32,
    pub(in crate::app) grid: Color32,
    pub(in crate::app) point: Color32,
    pub(in crate::app) line: Color32,
    pub(in crate::app) reference: Color32,
    pub(in crate::app) contour: Color32,
    pub(in crate::app) empty: Color32,
}

pub(in crate::app) fn palette(theme: Theme) -> Colors {
    // Text, axes, the best-so-far line and empty plots copy the demo kit v1
    // tokens (`demo-kit/tokens.css`: text, muted, border, accent,
    // surface-2); points, references and contours are data colors.
    if theme == Theme::Dark {
        Colors {
            text: Color32::from_rgb(0xd4, 0xd4, 0xd4),
            weak: Color32::from_rgb(0xb0, 0xb0, 0xb0),
            grid: Color32::from_rgb(0x4a, 0x4a, 0x4a),
            point: Color32::from_rgb(0x9a, 0x9f, 0xab),
            line: Color32::from_rgb(0x7c, 0x91, 0xd9),
            reference: Color32::from_rgb(0xc8, 0xcb, 0xd2),
            contour: Color32::from_black_alpha(90),
            empty: Color32::from_rgb(0x3c, 0x3c, 0x3c),
        }
    } else {
        Colors {
            text: Color32::from_rgb(0x22, 0x22, 0x26),
            weak: Color32::from_rgb(0x5b, 0x5b, 0x65),
            grid: Color32::from_rgb(0xd7, 0xd7, 0xd7),
            point: Color32::from_rgb(0x7a, 0x80, 0x8c),
            line: Color32::from_rgb(0x53, 0x69, 0xc1),
            reference: Color32::from_rgb(0x5a, 0x5f, 0x6b),
            contour: Color32::from_black_alpha(80),
            empty: Color32::from_rgb(0xe7, 0xe7, 0xe7),
        }
    }
}

/// Copies the demo kit v1 tokens into egui's style for one scheme.
///
/// The canvas background is `--demo-surface`, like the page's panels, and
/// egui's own text, strokes, links and selection take the kit's text, border
/// and accent.
pub fn apply_kit(style: &mut egui::Style, theme: Theme) {
    let colors = palette(theme);
    let (surface, background, accent) = if theme == Theme::Dark {
        (
            Color32::from_rgb(0x2f, 0x2f, 0x2f),
            Color32::from_rgb(0x1f, 0x1f, 0x1f),
            Color32::from_rgb(0x7c, 0x91, 0xd9),
        )
    } else {
        (
            Color32::from_rgb(0xf0, 0xf0, 0xf0),
            Color32::WHITE,
            Color32::from_rgb(0x53, 0x69, 0xc1),
        )
    };
    let visuals = &mut style.visuals;
    visuals.panel_fill = surface;
    visuals.window_fill = surface;
    visuals.extreme_bg_color = background;
    visuals.hyperlink_color = accent;
    visuals.selection.bg_fill = accent;
    visuals.widgets.noninteractive.fg_stroke.color = colors.text;
    visuals.widgets.noninteractive.bg_stroke.color = colors.grid;
}

/// The demo kit's typeface, Inter 4.000 Regular, under the SIL Open Font
/// License 1.1 (`fonts/OFL-Inter.txt`).
const INTER: &[u8] = include_bytes!("../../fonts/Inter-Regular.otf");

/// Puts Inter first in egui's proportional family, as the kit's
/// `--demo-font` does for the page's chrome.
///
/// egui's bundled fonts stay behind it as fallbacks for the glyphs Inter
/// lacks; monospace text keeps egui's Hack.
pub fn install_fonts(ctx: &egui::Context) {
    ctx.add_font(egui::FontInsert::new(
        "Inter",
        egui::FontData::from_static(INTER),
        vec![egui::InsertFontFamily {
            family: egui::FontFamily::Proportional,
            priority: egui::FontPriority::Highest,
        }],
    ));
}

/// The first font of the context's proportional family, the font the
/// canvas's text is drawn in.
///
/// Valid only after the context's first pass, like [`egui::Context::fonts`].
#[must_use]
pub fn canvas_font(ctx: &egui::Context) -> Option<String> {
    ctx.fonts(|fonts| {
        fonts
            .definitions()
            .families
            .get(&egui::FontFamily::Proportional)?
            .first()
            .cloned()
    })
}

/// The canvas's panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Panels {
    /// The function heatmap's area.
    pub function: Rect,
    /// The model map's area, when it is on.
    pub model: Option<Rect>,
    /// The chart's area.
    pub chart: Rect,
    /// The policy animation's strip across the bottom, when it is shown.
    pub policy: Option<Rect>,
}

/// Lays the panels out: the maps and the chart in one row when the canvas is
/// wide enough for full-height maps (or nearly), else the maps above the
/// chart, side by side when two fit at a readable size.
///
/// The policy panel, when shown, is a strip [`POLICY_HEIGHT`] tall across the
/// canvas's bottom, and the other panels share the rest as without it.
#[must_use]
pub fn layout(rect: Rect, model: bool, policy: bool) -> Panels {
    let (rect, policy) = if policy {
        let top = (rect.bottom() - POLICY_HEIGHT).max(rect.top());
        (
            Rect::from_min_max(
                rect.min,
                egui::pos2(rect.right(), (top - GAP).max(rect.top())),
            ),
            Some(Rect::from_min_max(egui::pos2(rect.left(), top), rect.max)),
        )
    } else {
        (rect, None)
    };
    if let Some(panels) = wide_layout(rect, model, policy) {
        return panels;
    }
    stacked_layout(rect, model, policy)
}

fn wide_layout(rect: Rect, model: bool, policy: Option<Rect>) -> Option<Panels> {
    let maps = if model { 2.0 } else { 1.0 };
    let extra_width = MAP_LEFT + MAP_RIGHT;
    let extra_height = TITLE_HEIGHT + MAP_BOTTOM;
    let full = rect.height() - extra_height + extra_width;
    let room = (rect.width() - CHART_MIN_WIDTH - GAP * maps) / maps;
    let width = full.min(room);
    if width >= 0.75 * full && width >= 200.0 && rect.height() >= CHART_MIN_HEIGHT {
        let function = Rect::from_min_size(rect.min, egui::vec2(width, rect.height()));
        let model = model.then(|| {
            Rect::from_min_size(
                egui::pos2(function.right() + GAP, rect.top()),
                egui::vec2(width, rect.height()),
            )
        });
        let left = model.unwrap_or(function).right() + GAP;
        return Some(Panels {
            function,
            model,
            chart: Rect::from_min_max(egui::pos2(left, rect.top()), rect.max),
            policy,
        });
    }
    None
}

fn stacked_layout(rect: Rect, model: bool, policy: Option<Rect>) -> Panels {
    let extra_width = MAP_LEFT + MAP_RIGHT;
    let extra_height = TITLE_HEIGHT + MAP_BOTTOM;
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
    let function = Rect::from_min_size(rect.min, egui::vec2(width, height));
    let model = model.then(|| {
        if side_by_side {
            Rect::from_min_size(
                egui::pos2(function.right() + GAP, rect.top()),
                egui::vec2(width, height),
            )
        } else {
            Rect::from_min_size(
                egui::pos2(rect.left(), function.bottom() + GAP),
                egui::vec2(width, height),
            )
        }
    });
    let top = model.unwrap_or(function).bottom() + GAP;
    Panels {
        function,
        model,
        chart: Rect::from_min_max(egui::pos2(rect.left(), top.min(rect.bottom())), rect.max),
        policy,
    }
}

/// A map panel's square plot, centred between its margins, or `None` when
/// the panel is too small to draw it.
pub(in crate::app) fn map_plot(area: Rect) -> Option<Rect> {
    let room = area.width() - MAP_LEFT - MAP_RIGHT;
    let side = room.min(area.height() - TITLE_HEIGHT - MAP_BOTTOM);
    (side >= 60.0).then(|| {
        Rect::from_min_size(
            egui::pos2(
                area.left() + MAP_LEFT + (room - side) / 2.0,
                area.top() + TITLE_HEIGHT,
            ),
            egui::vec2(side, side),
        )
    })
}

/// A value to three significant digits (every integer digit from 100 up), in
/// scientific notation when very large or small.
#[must_use]
#[expect(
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
pub(in crate::app) fn tick(low: f64, high: f64) -> String {
    format!("{}", f64::midpoint(low, high))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use egui::{Context, Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape};

    use super::{Pace, Session, View};
    use crate::belief::ModelMap;
    use crate::cartpole;
    use crate::chart::ChartKind;
    use crate::controller::{Controller, RunConfig, SamplerChoice, SchedulerChoice, Status};
    use crate::landscape::{BrushKind, BrushSize, Landscape};
    use crate::problem::Problem;

    fn session_of(config: RunConfig, pace: Pace) -> Session {
        Session::new(Controller::try_new(config).unwrap(), pace, false)
    }

    fn session(pace: Pace) -> Session {
        session_of(
            RunConfig::new_with_demo(
                Problem::Rastrigin,
                SamplerChoice::Cmaes,
                SchedulerChoice::None,
            ),
            pace,
        )
    }

    fn render(s: &mut Session, size: egui::Vec2) -> usize {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(egui::pos2(0.0, 0.0), size)),
            ..Default::default()
        };
        crate::run_headless(&Context::default(), input, |ui| {
            s.show(ui);
        })
        .shapes
        .len()
    }

    #[test]
    fn the_canvas_draws_its_text_in_the_kits_inter() {
        let width = |ctx: &Context| {
            let mut width = 0.0;
            crate::run_headless(ctx, RawInput::default(), |ui| {
                width = ui
                    .painter()
                    .layout_no_wrap(
                        "Trials 100 best 0.0421".to_owned(),
                        egui::FontId::proportional(14.0),
                        egui::Color32::WHITE,
                    )
                    .size()
                    .x;
            });
            width
        };
        let stock = Context::default();
        let stock_width = width(&stock);
        let kit = Context::default();
        super::install_fonts(&kit);
        let kit_width = width(&kit);
        assert_eq!(super::canvas_font(&kit).as_deref(), Some("Inter"));
        assert_ne!(
            super::canvas_font(&stock).as_deref(),
            Some("Inter"),
            "egui's stock proportional font is not Inter"
        );
        // Laid out in another face, the same line takes another width.
        assert!(
            (kit_width - stock_width).abs() > 1.0,
            "Inter {kit_width} against egui's default {stock_width}"
        );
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
        assert_eq!(fast.controller.records().len(), 100);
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
        assert_eq!(s.controller.records().len(), 100);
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
        let rect = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1232.0, 424.0));
        let panels = super::layout(rect, true, false);
        let model = panels.model.unwrap();
        assert!(panels.function.right() < model.left() && model.right() < panels.chart.left());
        assert!((panels.function.height() - 424.0).abs() < 1e-3);
        assert!(panels.chart.width() >= 300.0);
        assert_eq!(panels.policy, None);
        // CartPole's policy panel is a strip across the bottom; the page
        // gives its canvas that much more height, so the other panels keep
        // their size.
        let below = super::POLICY_HEIGHT + super::GAP;
        let taller = Rect::from_min_size(rect.min, rect.size() + egui::vec2(0.0, below));
        let learner = super::layout(taller, true, true);
        let policy = learner.policy.unwrap();
        assert_eq!(
            (learner.function, learner.model, learner.chart),
            (panels.function, panels.model, panels.chart)
        );
        assert!(learner.chart.bottom() < policy.top());
        assert!((policy.height() - super::POLICY_HEIGHT).abs() < 1e-3);
        assert!((policy.width() - taller.width()).abs() < 1e-3 && taller.contains_rect(policy));
        // Without the model, the chart takes the rest of the row.
        let single = super::layout(rect, false, false);
        assert!(single.model.is_none() && single.chart.width() > 700.0);
        // A tablet: two maps side by side above the chart.
        let rect = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(700.0, 590.0));
        let panels = super::layout(rect, true, false);
        let model = panels.model.unwrap();
        assert!(panels.function.right() < model.left());
        assert!(model.bottom() < panels.chart.top() && panels.chart.height() >= 200.0);
        // Phones: everything stacked, nothing outside the canvas.
        for (width, height) in [(270.0, 720.0), (340.0, 860.0)] {
            let rect = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(width, height));
            let panels = super::layout(rect, true, false);
            let model = panels.model.unwrap();
            assert!(panels.function.bottom() < model.top(), "{width}");
            assert!(model.bottom() < panels.chart.top(), "{width}");
            assert!(panels.chart.height() >= 200.0, "{width}: {panels:?}");
            for panel in [panels.function, model, panels.chart] {
                assert!(rect.contains_rect(panel), "{width}: {panel:?}");
            }
            assert!(super::map_plot(panels.function).is_some(), "{width}");
            // The page gives CartPole's canvas room for the policy strip,
            // so the maps keep their size.
            let taller = Rect::from_min_size(rect.min, rect.size() + egui::vec2(0.0, below));
            let learner = super::layout(taller, true, true);
            let policy = learner.policy.unwrap();
            assert_eq!(learner.function, panels.function, "{width}");
            assert!(learner.chart.bottom() < policy.top(), "{width}");
            assert!(learner.chart.height() >= 200.0, "{width}: {learner:?}");
            assert!(taller.contains_rect(policy), "{width}: {policy:?}");
        }
    }

    #[test]
    fn stacked_maps_reserve_the_axis_and_title_margins() {
        let rect = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(270.0, 784.0));
        let panels = super::layout(rect, true, false);
        let model = panels.model.expect("the model map is shown");

        assert_eq!(panels.function.height().to_bits(), 274.0_f32.to_bits());
        assert_eq!(model.height().to_bits(), 274.0_f32.to_bits());
        assert_eq!(panels.chart.height().to_bits(), 212.0_f32.to_bits());
        assert_eq!(
            super::map_plot(panels.function),
            Some(Rect::from_min_max(
                egui::pos2(32.0, 36.0),
                egui::pos2(248.0, 252.0),
            ))
        );
    }

    #[test]
    fn the_heatmap_follows_a_problem_change() {
        let mut s = session(Pace::Fast);
        render(&mut s, egui::vec2(1232.0, 424.0));
        let shown = |s: &Session| s.function_map.as_ref().map(|map| map.problem.clone());
        assert_eq!(shown(&s), Some(Problem::Rastrigin));
        s.controller
            .reconfigure(
                Problem::Himmelblau,
                SamplerChoice::Grid,
                SchedulerChoice::None,
            )
            .expect("valid problem reconfiguration");
        render(&mut s, egui::vec2(1232.0, 424.0));
        assert_eq!(shown(&s), Some(Problem::Himmelblau));
    }

    #[test]
    fn the_model_map_follows_the_run() {
        let mut s = session_of(
            RunConfig::new_with_demo(Problem::Ackley, SamplerChoice::GpEi, SchedulerChoice::None),
            Pace::Fast,
        );
        let size = egui::vec2(1232.0, 424.0);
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
        s.controller.reset().expect("reset succeeds");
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
                screen_rect: Some(Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1232.0, 424.0),
                )),
                ..Default::default()
            };
            let mut busy = false;
            crate::run_headless(&ctx, input, |ui| busy = s.show_timed(ui, &clock));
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
                screen: Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 480.0)),
                time: 0.0,
            }
        }

        fn frame(&mut self, s: &mut Session, events: Vec<Event>) -> FullOutput {
            self.time += 0.05;
            let input = RawInput {
                screen_rect: Some(self.screen),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            crate::run_headless(&self.ctx, input, |ui| {
                s.show(ui);
            })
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
            RunConfig::new_with_demo(
                Problem::new_with_custom(Landscape::new()),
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
        assert!(s.controller.start(), "the run starts");
        assert!(s.controller.tick(), "the run takes its first step");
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
        let from = plot.left_center() + egui::vec2(10.0, 0.0);
        let to = plot.right_center() - egui::vec2(10.0, 0.0);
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
        s.controller
            .reconfigure(
                Problem::Rastrigin,
                SamplerChoice::Tpe,
                SchedulerChoice::None,
            )
            .expect("valid problem reconfiguration");
        pointer.click(&mut s, plot.center());
        assert_eq!(s.custom().source(), before);
        assert_eq!(s.controller.config().problem, Problem::Rastrigin);
        // Choosing the custom function again runs the drawn one.
        s.run_custom().expect("custom run starts");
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
            for at in [plot.center(), plot.left_top() + egui::vec2(5.0, 5.0)] {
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
        let at =
            super::super::paint::screen_mapper(&problem, painted.function.unwrap())(&record.params)
                .unwrap();
        let reading = s.function_reading(&problem, painted.function.unwrap(), at);
        assert!(reading[0].starts_with("Trial "), "{reading:?}");
        assert_eq!(s.controller.sequence_digest(), digest);
    }

    /// Every shape a frame painted, nested shape lists flattened.
    fn painted_shapes(output: &FullOutput) -> Vec<&Shape> {
        fn push<'a>(shape: &'a Shape, out: &mut Vec<&'a Shape>) {
            if let Shape::Vec(shapes) = shape {
                for shape in shapes {
                    push(shape, out);
                }
            } else {
                out.push(shape);
            }
        }
        let mut out = Vec::new();
        for clipped in &output.shapes {
            push(&clipped.shape, &mut out);
        }
        out
    }

    /// A session ten trials into a CMA-ES run, painted once.
    fn ten_trials(pointer: &mut Pointer) -> Session {
        let mut s = session(Pace::Fast);
        s.controller.start();
        for _ in 0..10 {
            s.controller.tick();
        }
        pointer.frame(&mut s, vec![]);
        s
    }

    /// The function map fades older trials, so its dots differ in opacity.
    #[test]
    fn the_function_map_fades_older_trials() {
        let mut pointer = Pointer::new();
        let mut s = ten_trials(&mut pointer);
        let output = pointer.frame(&mut s, vec![]);
        let plot = s.painted().function.unwrap();
        let alphas: Vec<u8> = painted_shapes(&output)
            .into_iter()
            .filter_map(|shape| match shape {
                Shape::Circle(dot)
                    if (dot.radius - 3.0).abs() < f32::EPSILON
                        && dot.fill.a() > 0
                        && plot.contains(dot.center) =>
                {
                    Some(dot.fill.a())
                }
                _ => None,
            })
            .collect();
        assert!(alphas.len() >= 2, "{alphas:?}");
        assert!(alphas.iter().min() < alphas.iter().max(), "{alphas:?}");
    }

    /// Hovering the function map shows its reading as a tooltip.
    #[test]
    fn hovering_the_function_map_shows_its_reading() {
        let mut pointer = Pointer::new();
        pointer.ctx.all_styles_mut(|style| {
            style.interaction.tooltip_delay = 0.0;
            style.interaction.show_tooltips_only_when_still = false;
        });
        let mut s = ten_trials(&mut pointer);
        let shows_reading = |output: &FullOutput| {
            painted_shapes(output).into_iter().any(|shape| {
                matches!(shape, Shape::Text(text) if text.galley.text().starts_with("f(x, y) = "))
            })
        };
        assert!(!shows_reading(&pointer.frame(&mut s, vec![])));
        let at = s.painted().function.unwrap().center();
        pointer.frame(&mut s, vec![Event::PointerMoved(at)]);
        assert!(shows_reading(&pointer.frame(&mut s, vec![])));
    }

    #[test]
    fn a_refused_stroke_leaves_a_notice_and_the_run() {
        let mut s = custom_session();
        let long = format!("{} + 0*x", "1 + ".repeat(1000));
        s.set_custom(Landscape::parse(&long).unwrap())
            .expect("valid long custom function starts");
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
        s.set_custom(Landscape::new())
            .expect("default custom function starts");
        assert_eq!(s.notice(), None);
    }

    #[test]
    fn a_session_adopts_the_custom_function_it_starts_with() {
        let drawn = Landscape::parse("x^2 + y").unwrap();
        let s = session_of(
            RunConfig::new_with_demo(
                Problem::new_with_custom(drawn.clone()),
                SamplerChoice::Random,
                SchedulerChoice::None,
            ),
            Pace::Fast,
        );
        assert_eq!(**s.custom(), drawn);
        assert_eq!(
            session(Pace::Fast).custom().source(),
            Landscape::new().source()
        );
    }

    #[test]
    fn midpoint_ticks_follow_the_bounds() {
        assert_eq!(super::tick(-5.12, 5.12), "0");
        assert_eq!(super::tick(-1.0, 3.0), "1");
        assert_eq!(super::tick(-2.0, 2.0), "0");
    }

    #[test]
    fn compact_numbers_keep_three_significant_digits() {
        assert_eq!(super::compact(0.0), "0");
        assert_eq!(super::compact(80.706), "80.7");
        assert_eq!(super::compact(2.5), "2.5");
        assert_eq!(super::compact(-0.012_345), "-0.0123");
        assert_eq!(super::compact(1234.6), "1235");
        assert_eq!(super::compact(2.0e-6), "2.00e-6");
        assert_eq!(super::compact(3.5e7), "3.50e7");
    }

    /// Renders `s` once with a clock that jumps a second per reading, so the
    /// learner's heatmap gains one cell per frame. Returns whether the canvas
    /// wants another frame.
    fn render_timed(ctx: &Context, s: &mut Session, size: egui::Vec2, time: f64) -> bool {
        let now = Cell::new(0.0);
        let clock = || {
            now.set(now.get() + 1.0);
            now.get()
        };
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(egui::pos2(0.0, 0.0), size)),
            time: Some(time),
            ..Default::default()
        };
        let mut busy = false;
        crate::run_headless(ctx, input, |ui| busy = s.show_timed(ui, &clock));
        busy
    }

    /// The cart-pole heatmap fills a cell per expiring frame, its partial
    /// picture shown meanwhile, and the policy panel replays the best
    /// completed trial at 50 steps per second (a static frame under reduced
    /// motion), in every layout.
    #[test]
    fn cartpole_samples_its_landscape_and_replays_the_best_policy() {
        let config =
            RunConfig::new_with_demo(Problem::Cartpole, SamplerChoice::Tpe, SchedulerChoice::None);
        let ctx = Context::default();
        let mut s = session_of(config, Pace::Fast);
        let size = egui::vec2(1232.0, 424.0 + super::POLICY_HEIGHT + super::GAP);
        assert!(
            render_timed(&ctx, &mut s, size, 0.0),
            "the landscape is pending"
        );
        // Another test of this process may have finished the landscape.
        if super::LEARNER_LANDSCAPE.get().is_none() {
            assert_eq!(s.landscape_progress(), Some((1, 49 * 49)));
            assert!(render_timed(&ctx, &mut s, size, 0.0));
            assert_eq!(s.landscape_progress(), Some((2, 49 * 49)));
            assert!(s.function_map.is_none());
        }
        let painted = *s.painted();
        assert!(painted.function.is_some() && painted.policy.is_some());
        assert!(s.replay.is_none(), "no trial, no policy");

        s.controller.start();
        while s.controller.tick() {}
        let best = s.controller.best().unwrap().clone();
        let _ = render_timed(&ctx, &mut s, size, 10.0);
        let replay = s.replay.as_ref().expect("a completed trial has a policy");
        assert_eq!(replay.number, best.number);
        assert_eq!(replay.states, cartpole::replay(&best.policy.unwrap()));
        let steps = replay.states.len() - 1;
        assert!(steps > 0);
        // Half a second in (step 25), the replay still wants frames.
        assert!(render_timed(&ctx, &mut s, size, 10.5));
        let replay = s.replay.as_ref().unwrap();
        assert!((replay.started - 10.0).abs() < 1e-9);

        // Reduced motion: the last step, and no frame wanted for it.
        s.reduced_motion = true;
        let busy = render_timed(&ctx, &mut s, size, 11.0);
        assert_eq!(busy, s.landscape_progress().is_some());

        for size in [
            egui::vec2(700.0, 802.0),
            egui::vec2(270.0, 932.0),
            egui::vec2(340.0, 1072.0),
        ] {
            let _ = render_timed(&ctx, &mut s, size, 12.0);
            let painted = *s.painted();
            let screen = Rect::from_min_size(egui::pos2(0.0, 0.0), size);
            let policy = painted.policy.expect("the policy panel fits");
            let chart = painted.chart.expect("the chart fits");
            assert!(screen.contains_rect(policy), "{size:?}: {policy:?}");
            assert!(chart.bottom() < policy.top(), "{size:?}");
            assert!(painted.function.is_some(), "{size:?}");
        }
    }

    #[test]
    fn every_state_and_view_renders_headless() {
        let configs = [
            RunConfig::new_with_demo(
                Problem::Rastrigin,
                SamplerChoice::Cmaes,
                SchedulerChoice::None,
            ),
            RunConfig::new_with_demo(
                Problem::Himmelblau,
                SamplerChoice::Carbs,
                SchedulerChoice::Median,
            ),
            RunConfig::new_with_demo(
                Problem::Rosenbrock,
                SamplerChoice::Tpe,
                SchedulerChoice::FreezeThaw,
            ),
            RunConfig::new_with_demo(Problem::Ackley, SamplerChoice::Tpe, SchedulerChoice::None),
            RunConfig::new_with_demo(
                Problem::new_with_custom(Landscape::new()),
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
            egui::vec2(1232.0, 424.0),
            egui::vec2(700.0, 590.0),
            egui::vec2(270.0, 720.0),
            egui::vec2(340.0, 860.0),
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
