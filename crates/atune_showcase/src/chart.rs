//! The demo's own charts beside `atune_gui`'s history chart: each
//! trial's gap to the reference minimum on a log scale, and each parameter
//! per trial.
//!
//! Painting only; the numbers come from the controller's records.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke};

use crate::controller::{Controller, DEFAULT_BUDGET, TrialOutcome, TrialRecord};
use crate::problem::Bound;
use egui::StrokeKind;

/// The smallest gap the log-scale chart resolves; smaller gaps (and a custom
/// function's values below its grid's lowest point) sit on this floor.
pub const GAP_FLOOR: f64 = 1e-6;

/// Which chart the page shows beside the maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChartKind {
    /// `atune_gui`'s history: each value and the best so far (CARBS: value
    /// against cost with its Pareto front).
    Values,
    /// Each trial's gap to the reference minimum, log scale.
    Gap,
    /// Each parameter per trial.
    Params,
}

impl ChartKind {
    /// Every choice, in display order.
    pub const ALL: [Self; 3] = [Self::Values, Self::Gap, Self::Params];

    /// The stable identifier used in URLs and form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Values => "values",
            Self::Gap => "gap",
            Self::Params => "params",
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.slug() == slug)
    }
}

/// The colors a chart paints with, from the canvas theme.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    /// Labels and the best-so-far line's caption.
    pub text: Color32,
    /// Axis labels and frames.
    pub weak: Color32,
    /// Faint grid lines.
    pub grid: Color32,
    /// Completed trials.
    pub point: Color32,
    /// The best-so-far line.
    pub line: Color32,
    /// The lowest completed value's ring.
    pub best: Color32,
    /// Reference lines (the minimizers' coordinates).
    pub reference: Color32,
}

/// Paints each trial's gap `value − reference` on a log scale, with the
/// best-so-far gap as a step line.
///
/// Pruned and paused trials are hollow: their value is a partial report.
/// Returns the plot rectangle, if it fits.
pub fn paint_gap(
    painter: &Painter,
    area: Rect,
    controller: &Controller,
    reference: f64,
    palette: Palette,
) -> Option<Rect> {
    let plot = inner(area, 46.0)?;
    let records = controller.records();
    let gap_plot = GapPlot::new(plot, records, reference);
    let x = trial_axis(controller, plot);
    paint_gap_grid(painter, &gap_plot, palette);
    frame(painter, plot, controller, palette);
    paint_gap_trials(painter, records, &gap_plot, &x, palette);
    Some(plot)
}

struct GapPlot {
    rect: Rect,
    reference: f64,
    low: f64,
    high: f64,
    lowest: f64,
}

impl GapPlot {
    fn new(rect: Rect, records: &[TrialRecord], reference: f64) -> Self {
        let (lowest, highest) = records
            .iter()
            .map(|record| (record.value - reference).max(GAP_FLOOR))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), gap| {
                (low.min(gap), high.max(gap))
            });
        let (mut low, mut high) = if lowest <= highest {
            (lowest.log10().floor(), highest.log10().ceil())
        } else {
            (-2.0, 2.0)
        };
        if high - low < 2.0 {
            high = low + 2.0;
        }
        low = low.max(GAP_FLOOR.log10());
        Self {
            rect,
            reference,
            low,
            high,
            lowest,
        }
    }

    fn y(&self, gap: f64) -> f32 {
        let t = ((gap.log10() - self.low) / (self.high - self.low)).clamp(0.0, 1.0);
        self.rect.bottom() - self.rect.height() * screen_fraction(t)
    }

    fn gap(&self, value: f64) -> f64 {
        (value - self.reference).max(GAP_FLOOR)
    }
}

fn paint_gap_grid(painter: &Painter, plot: &GapPlot, palette: Palette) {
    // Decade grid lines, labelled sparsely enough to stay legible.
    let decades = (plot.high - plot.low).round().max(1.0);
    let every = (decades / 6.0).ceil().max(1.0);
    let mut decade = plot.low;
    while decade <= plot.high + 0.5 {
        let at = plot.y(10_f64.powf(decade));
        painter.line_segment(
            [
                egui::pos2(plot.rect.left(), at),
                egui::pos2(plot.rect.right(), at),
            ],
            Stroke::new(1.0, palette.grid),
        );
        if ((decade - plot.low) / every).fract().abs() < 1e-9 {
            let label = if (decade - GAP_FLOOR.log10()).abs() < 1e-9 && plot.lowest <= GAP_FLOOR {
                format!("≤{}", decade_label(decade))
            } else {
                decade_label(decade)
            };
            painter.text(
                egui::pos2(plot.rect.left() - 4.0, at),
                Align2::RIGHT_CENTER,
                label,
                FontId::proportional(11.0),
                palette.weak,
            );
        }
        decade += 1.0;
    }
}

fn paint_gap_trials(
    painter: &Painter,
    records: &[TrialRecord],
    plot: &GapPlot,
    x: &impl Fn(&TrialRecord) -> f32,
    palette: Palette,
) {
    let mut best: Option<f64> = None;
    let mut line: Vec<Pos2> = Vec::new();
    for record in records {
        let at = egui::pos2(x(record), plot.y(plot.gap(record.value)));
        if record.outcome == TrialOutcome::Complete {
            painter.circle_filled(at, 2.5, palette.point);
            if best.is_none_or(|b| record.value < b) {
                if let Some(last) = line.last().copied() {
                    line.push(egui::pos2(at.x, last.y));
                }
                best = Some(record.value);
                line.push(egui::pos2(at.x, plot.y(plot.gap(record.value))));
            }
        } else {
            painter.circle_stroke(at, 2.5, Stroke::new(1.0, palette.point));
        }
    }
    if let (Some(last), Some(best)) = (line.last().copied(), best) {
        line.push(egui::pos2(plot.rect.right(), last.y));
        painter.add(Shape::line(line, Stroke::new(2.0, palette.line)));
        painter.text(
            egui::pos2(plot.rect.right() - 2.0, plot.y(plot.gap(best)) - 3.0),
            Align2::RIGHT_BOTTOM,
            format!("best gap {}", short_gap(plot.gap(best))),
            FontId::proportional(11.0),
            palette.text,
        );
    }
}

/// Paints each parameter against the trial number, one strip per parameter,
/// with dashed lines at the minimizers' coordinates. Returns the strips.
#[expect(
    clippy::cast_precision_loss,
    reason = "chart coordinates fit f32 screen space"
)]
pub fn paint_params(
    painter: &Painter,
    area: Rect,
    controller: &Controller,
    minimizers: &[[f64; 2]],
    palette: Palette,
) -> Vec<Rect> {
    let bounds = controller.config().problem.bounds();
    let Some(plot) = inner(area, 40.0) else {
        return Vec::new();
    };
    let count = bounds.len().max(1) as f32;
    let gap = 14.0;
    let strip_height = (plot.height() - gap * (count - 1.0)) / count;
    if strip_height < 30.0 {
        return Vec::new();
    }
    let x = trial_axis(controller, plot);
    let mut strips = Vec::new();
    for (index, bound) in bounds.iter().enumerate() {
        let top = plot.top() + (strip_height + gap) * index as f32;
        let strip = Rect::from_min_size(
            egui::pos2(plot.left(), top),
            egui::vec2(plot.width(), strip_height),
        );
        paint_param_strip(painter, strip, bound, index, controller, &x, palette);
        paint_param_references(painter, strip, bound, index, minimizers, palette);
        strips.push(strip);
    }
    if let Some(last) = strips.last() {
        trial_ticks(painter, *last, controller, palette);
    }
    strips
}

fn paint_param_strip(
    painter: &Painter,
    strip: Rect,
    bound: &Bound,
    index: usize,
    controller: &Controller,
    x: &impl Fn(&TrialRecord) -> f32,
    palette: Palette,
) {
    paint_param_axis(painter, strip, bound, palette);
    paint_param_trials(painter, strip, bound, index, controller, x, palette);
}

fn parameter_y(value: f64, bound: &Bound, strip: Rect) -> f32 {
    let t = ((value - bound.low) / (bound.high - bound.low)).clamp(0.0, 1.0);
    strip.bottom() - strip.height() * screen_fraction(t)
}

/// A position in `[0, 1]` along an axis, in `f32` screen space.
#[expect(
    clippy::cast_possible_truncation,
    reason = "chart coordinates fit f32 screen space"
)]
fn screen_fraction(t: f64) -> f32 {
    t as f32
}

fn paint_param_axis(painter: &Painter, strip: Rect, bound: &Bound, palette: Palette) {
    painter.rect_stroke(
        strip,
        0.0,
        Stroke::new(1.0, palette.grid),
        StrokeKind::Inside,
    );
    for (value, align) in [
        (bound.high, Align2::RIGHT_TOP),
        (bound.low, Align2::RIGHT_BOTTOM),
    ] {
        painter.text(
            egui::pos2(strip.left() - 4.0, parameter_y(value, bound, strip)),
            align,
            format!("{value}"),
            FontId::proportional(11.0),
            palette.weak,
        );
    }
    painter.text(
        egui::pos2(strip.left() - 22.0, strip.center().y),
        Align2::CENTER_CENTER,
        bound.name,
        FontId::proportional(13.0),
        palette.text,
    );
    if bound.label != bound.name {
        // A named parameter (CartPole's) says what it is inside its strip.
        painter.text(
            egui::pos2(strip.left() + 4.0, strip.top() + 3.0),
            Align2::LEFT_TOP,
            bound.label,
            FontId::proportional(11.0),
            palette.weak,
        );
    }
}

fn paint_param_references(
    painter: &Painter,
    strip: Rect,
    bound: &Bound,
    index: usize,
    minimizers: &[[f64; 2]],
    palette: Palette,
) {
    for minimizer in minimizers {
        if let Some(value) = minimizer.get(index) {
            let at = parameter_y(*value, bound, strip);
            painter.add(Shape::dashed_line(
                &[egui::pos2(strip.left(), at), egui::pos2(strip.right(), at)],
                Stroke::new(1.0, palette.reference),
                5.0,
                4.0,
            ));
        }
    }
}

fn paint_param_trials(
    painter: &Painter,
    strip: Rect,
    bound: &Bound,
    index: usize,
    controller: &Controller,
    x: &impl Fn(&TrialRecord) -> f32,
    palette: Palette,
) {
    let best = controller.best().map(|record| record.number);
    for record in controller.records() {
        let Some(value) = record.params.get(index) else {
            continue;
        };
        let at = egui::pos2(x(record), parameter_y(*value, bound, strip));
        if record.outcome == TrialOutcome::Complete {
            painter.circle_filled(at, 2.5, palette.point);
        } else {
            painter.circle_stroke(at, 2.5, Stroke::new(1.0, palette.point));
        }
        if Some(record.number) == best && record.outcome == TrialOutcome::Complete {
            painter.circle_stroke(at, 5.5, Stroke::new(2.0, palette.best));
        }
    }
}

/// The plot inside a chart area, leaving `left` points for the y labels and
/// room for the trial axis below.
fn inner(area: Rect, left: f32) -> Option<Rect> {
    let plot = Rect::from_min_max(
        egui::pos2(area.left() + left, area.top() + 8.0),
        egui::pos2(area.right() - 10.0, area.bottom() - 30.0),
    );
    (plot.width() >= 60.0 && plot.height() >= 40.0).then_some(plot)
}

/// The last trial number on the trial axis: the budget's last up to the
/// default budget, and past it the last created so far, so a large budget's
/// trials are not squeezed against the axis's start (budgets have no upper
/// limit.
fn axis_last(controller: &Controller) -> u64 {
    controller
        .config()
        .budget
        .min(DEFAULT_BUDGET)
        .max(controller.trials_created())
        .saturating_sub(1)
        .max(1)
}

/// Maps a record to its x position: trial numbers from 0 to [`axis_last`].
#[expect(
    clippy::cast_precision_loss,
    reason = "a trial axis is drawn to f32 screen precision"
)]
fn trial_axis(controller: &Controller, plot: Rect) -> impl Fn(&TrialRecord) -> f32 {
    let span = axis_last(controller) as f32;
    move |record: &TrialRecord| plot.left() + plot.width() * (record.number as f32 / span).min(1.0)
}

/// The frame and trial axis under a single plot.
fn frame(painter: &Painter, plot: Rect, controller: &Controller, palette: Palette) {
    painter.rect_stroke(
        plot,
        0.0,
        Stroke::new(1.0, palette.grid),
        StrokeKind::Inside,
    );
    trial_ticks(painter, plot, controller, palette);
}

/// Trial-number ticks at the start, middle, and end of the trial axis.
#[expect(
    clippy::cast_precision_loss,
    reason = "a trial axis is drawn to f32 screen precision"
)]
fn trial_ticks(painter: &Painter, plot: Rect, controller: &Controller, palette: Palette) {
    let last = axis_last(controller);
    for (number, align) in [
        (0, Align2::LEFT_TOP),
        (last / 2, Align2::CENTER_TOP),
        (last, Align2::RIGHT_TOP),
    ] {
        let at = plot.left() + plot.width() * (number as f32 / last as f32);
        painter.text(
            egui::pos2(at, plot.bottom() + 4.0),
            align,
            number.to_string(),
            FontId::proportional(11.0),
            palette.weak,
        );
    }
    painter.text(
        egui::pos2(plot.center().x, plot.bottom() + 16.0),
        Align2::CENTER_TOP,
        "trial",
        FontId::proportional(11.0),
        palette.weak,
    );
}

/// A decade's label: `0.01`, `1`, `100`, or `1e-5` and `1e5` beyond.
fn decade_label(decade: f64) -> String {
    match decade.round() {
        d if (-3.0..=3.0).contains(&d) => format!("{}", 10_f64.powf(d)),
        d => format!("1e{d}"),
    }
}

/// A gap to three significant digits.
fn short_gap(gap: f64) -> String {
    if gap <= GAP_FLOOR {
        format!("≤{}", decade_label(GAP_FLOOR.log10()))
    } else if (0.01..1e4).contains(&gap) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the gap is in [0.01, 1e4), so its decade is in [-2, 3]"
        )]
        let digits = (2 - gap.log10().floor() as i32).max(0);
        format!("{gap:.*}", usize::try_from(digits).unwrap_or(0))
    } else {
        format!("{gap:.2e}")
    }
}

#[cfg(test)]
mod tests {
    use egui::{Context, RawInput, Rect};

    use super::{ChartKind, Palette, TrialOutcome, TrialRecord};
    use crate::controller::{Controller, RunConfig, SamplerChoice, SchedulerChoice, TrialOrigin};
    use crate::problem::{Bound, Problem};

    /// The trial axis spans a budget up to the default one, and past it grows
    /// with the trials created, so a large budget's first trials spread out.
    #[test]
    fn the_trial_axis_grows_past_the_default_budget() {
        let config = |budget| {
            RunConfig::new_with_demo(
                Problem::Rastrigin,
                SamplerChoice::Random,
                SchedulerChoice::None,
            )
            .with_budget(budget)
        };
        assert_eq!(
            super::axis_last(&Controller::try_new(config(24)).unwrap()),
            23
        );
        assert_eq!(
            super::axis_last(&Controller::try_new(config(100)).unwrap()),
            99
        );
        let mut large = Controller::try_new(config(100_000)).unwrap();
        assert_eq!(super::axis_last(&large), 99);
        large.start();
        while large.records().len() < 150 && large.tick() {}
        assert_eq!(large.trials_created(), 150);
        assert_eq!(super::axis_last(&large), 149);
    }

    #[test]
    fn chart_slugs_round_trip() {
        for kind in ChartKind::ALL {
            assert_eq!(ChartKind::from_slug(kind.slug()), Some(kind));
        }
        assert_eq!(ChartKind::from_slug("pie"), None);
    }

    #[test]
    fn labels_read_naturally() {
        assert_eq!(super::decade_label(-2.0), "0.01");
        assert_eq!(super::decade_label(0.0), "1");
        assert_eq!(super::decade_label(3.0), "1000");
        assert_eq!(super::decade_label(-6.0), "1e-6");
        assert_eq!(super::short_gap(1e-9), "≤1e-6");
        assert_eq!(super::short_gap(0.012_34), "0.0123");
        assert_eq!(super::short_gap(1.5), "1.50");
        assert_eq!(super::short_gap(123.456), "123");
        assert_eq!(super::short_gap(2e-4), "2.00e-4");
    }

    #[test]
    fn both_charts_paint_a_scheduled_run() {
        let mut controller = Controller::try_new(RunConfig::new_with_demo(
            Problem::Rosenbrock,
            SamplerChoice::Tpe,
            SchedulerChoice::Asha,
        ))
        .unwrap();
        let palette = Palette {
            text: egui::Color32::WHITE,
            weak: egui::Color32::GRAY,
            grid: egui::Color32::DARK_GRAY,
            point: egui::Color32::LIGHT_GRAY,
            line: egui::Color32::LIGHT_BLUE,
            best: egui::Color32::RED,
            reference: egui::Color32::WHITE,
        };
        for trials in [0, 1, 64] {
            controller.start();
            while controller.records().len() < trials && controller.tick() {}
            let ctx = Context::default();
            let area = Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(420.0, 300.0));
            let output = crate::run_headless(&ctx, RawInput::default(), |ui| {
                let painter = ui.painter().clone();
                assert!(super::paint_gap(&painter, area, &controller, 0.0, palette).is_some());
                let strips =
                    super::paint_params(&painter, area, &controller, &[[1.0, 1.0]], palette);
                let [first, second] = strips.as_slice() else {
                    panic!("expected two parameter strips");
                };
                assert!(first.bottom() < second.top());
            });
            assert!(output.shapes.len() > 10, "{trials} trials");
        }
    }

    fn trial_record(
        number: u64,
        value: f64,
        params: Vec<f64>,
        outcome: TrialOutcome,
    ) -> TrialRecord {
        TrialRecord {
            number,
            sampler_seed: number,
            params,
            value,
            cost: None,
            best_so_far: (outcome == TrialOutcome::Complete).then_some(value),
            outcome,
            origin: TrialOrigin::Fresh,
            policy: None,
        }
    }

    fn chart_palette() -> Palette {
        Palette {
            text: egui::Color32::WHITE,
            weak: egui::Color32::GRAY,
            grid: egui::Color32::DARK_GRAY,
            point: egui::Color32::LIGHT_GRAY,
            line: egui::Color32::LIGHT_BLUE,
            best: egui::Color32::RED,
            reference: egui::Color32::WHITE,
        }
    }

    fn assert_chart_coordinate(actual: f32, expected: f32) {
        assert!((actual - expected).abs() <= 0.01, "{actual} != {expected}");
    }

    #[test]
    fn gap_plot_uses_reference_floor_and_non_degenerate_log_range() {
        let rect = Rect::from_min_max(egui::pos2(10.0, 20.0), egui::pos2(210.0, 120.0));
        let records = [trial_record(0, 5.0, vec![], TrialOutcome::Complete)];
        let plot = super::GapPlot::new(rect, &records, 5.0);

        assert_eq!(plot.gap(4.0).to_bits(), super::GAP_FLOOR.to_bits());
        assert_eq!(plot.gap(5.0).to_bits(), super::GAP_FLOOR.to_bits());
        assert_eq!(plot.gap(7.0).to_bits(), 2.0_f64.to_bits());
        assert_eq!(plot.low.to_bits(), (-6.0_f64).to_bits());
        assert_eq!(plot.high.to_bits(), (-4.0_f64).to_bits());
        assert_eq!(plot.y(super::GAP_FLOOR).to_bits(), rect.bottom().to_bits());
        assert_eq!(plot.y(1e-5).to_bits(), rect.center().y.to_bits());
        assert_eq!(plot.y(1e-4).to_bits(), rect.top().to_bits());

        let empty = super::GapPlot::new(rect, &[], 5.0);
        assert_eq!(
            (empty.low.to_bits(), empty.high.to_bits()),
            ((-2.0_f64).to_bits(), 2.0_f64.to_bits())
        );
    }

    #[test]
    fn parameter_coordinates_clamp_to_strip_and_inner_requires_room() {
        let strip = Rect::from_min_max(egui::pos2(20.0, 30.0), egui::pos2(220.0, 130.0));
        let bound = Bound {
            name: "x",
            label: "x",
            low: -2.0,
            high: 2.0,
        };
        assert_eq!(
            super::parameter_y(-3.0, &bound, strip).to_bits(),
            strip.bottom().to_bits()
        );
        assert_eq!(
            super::parameter_y(-2.0, &bound, strip).to_bits(),
            strip.bottom().to_bits()
        );
        assert_eq!(
            super::parameter_y(0.0, &bound, strip).to_bits(),
            strip.center().y.to_bits()
        );
        assert_eq!(
            super::parameter_y(2.0, &bound, strip).to_bits(),
            strip.top().to_bits()
        );
        assert_eq!(
            super::parameter_y(3.0, &bound, strip).to_bits(),
            strip.top().to_bits()
        );

        let enough = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(120.0, 100.0));
        assert_eq!(
            super::inner(enough, 46.0),
            Some(Rect::from_min_max(
                egui::pos2(46.0, 8.0),
                egui::pos2(110.0, 70.0)
            ))
        );
        let too_narrow = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(115.0, 100.0));
        assert_eq!(super::inner(too_narrow, 46.0), None);
    }

    #[test]
    fn gap_grid_draws_each_decade_and_marks_the_floor_label() {
        let ctx = Context::default();
        let rect = Rect::from_min_max(egui::pos2(100.0, 20.0), egui::pos2(300.0, 200.0));
        let records = [
            trial_record(0, 5.0, vec![], TrialOutcome::Complete),
            trial_record(1, 1e19, vec![], TrialOutcome::Complete),
        ];
        let plot = super::GapPlot::new(rect, &records, 5.0);
        let output = crate::run_headless(&ctx, RawInput::default(), |ui| {
            super::paint_gap_grid(ui.painter(), &plot, chart_palette());
        });

        let lines: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::LineSegment { points, .. } => Some(points),
                _ => None,
            })
            .collect();
        assert_eq!(lines.len(), 26);
        assert!(lines.iter().all(|[left, right]| {
            left.x.to_bits() == rect.left().to_bits() && right.x.to_bits() == rect.right().to_bits()
        }));
        let labels: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::Text(text) => {
                    Some((text.galley.job.text.as_str(), text.pos, text.galley.size()))
                }
                _ => None,
            })
            .collect();
        let floor_label = labels
            .iter()
            .find_map(|(text, pos, size)| (*text == "≤1e-6").then_some((*pos, *size)))
            .expect("floor label");
        let label_texts: Vec<_> = labels.iter().map(|(text, _, _)| *text).collect();
        assert_eq!(label_texts, ["≤1e-6", "0.1", "1e4", "1e9", "1e14", "1e19"]);
        assert_chart_coordinate(floor_label.0.x + floor_label.1.x, rect.left() - 4.0);
        assert_chart_coordinate(
            floor_label.0.y + floor_label.1.y / 2.0,
            plot.y(super::GAP_FLOOR),
        );
    }

    #[test]
    fn gap_trials_label_the_lowest_completed_gap() {
        let ctx = Context::default();
        let rect = Rect::from_min_max(egui::pos2(100.0, 20.0), egui::pos2(300.0, 200.0));
        let records = [
            trial_record(0, 7.0, vec![], TrialOutcome::Complete),
            trial_record(1, 6.0, vec![], TrialOutcome::Complete),
        ];
        let plot = super::GapPlot::new(rect, &records, 5.0);
        let x =
            |record: &TrialRecord| 120.0 + f32::from(u16::try_from(record.number).unwrap()) * 20.0;
        let output = crate::run_headless(&ctx, RawInput::default(), |ui| {
            super::paint_gap_trials(ui.painter(), &records, &plot, &x, chart_palette());
        });
        let caption = output
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::Shape::Text(text) if text.galley.job.text == "best gap 1.00" => Some(text),
                _ => None,
            })
            .expect("best gap caption");
        let requested_y = plot.y(plot.gap(6.0)) - 3.0;
        assert_chart_coordinate(caption.pos.y + caption.galley.rect.bottom(), requested_y);
        assert_chart_coordinate(
            caption.pos.x + caption.galley.rect.right(),
            rect.right() - 2.0,
        );
    }

    #[test]
    fn parameter_axis_names_values_and_different_label_are_painted() {
        let ctx = Context::default();
        let strip = Rect::from_min_max(egui::pos2(60.0, 30.0), egui::pos2(260.0, 90.0));
        let bound = Bound {
            name: "x-axis",
            label: "X Parameter",
            low: -2.0,
            high: 2.0,
        };
        let output = crate::run_headless(&ctx, RawInput::default(), |ui| {
            super::paint_param_axis(ui.painter(), strip, &bound, chart_palette());
        });
        let texts: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::Text(text) => {
                    Some((text.galley.job.text.as_str(), text.pos, text.galley.size()))
                }
                _ => None,
            })
            .collect();

        for label in ["2", "-2", "x-axis", "X Parameter"] {
            assert!(
                texts.iter().any(|(text, _, _)| *text == label),
                "missing {label}"
            );
        }
        let high = texts
            .iter()
            .find_map(|(text, pos, size)| (*text == "2").then_some((*pos, *size)))
            .unwrap();
        assert_chart_coordinate(high.0.x + high.1.x, strip.left() - 4.0);
        assert_chart_coordinate(high.0.y, strip.top());
        let low = texts
            .iter()
            .find_map(|(text, pos, size)| (*text == "-2").then_some((*pos, *size)))
            .unwrap();
        assert_chart_coordinate(low.0.x + low.1.x, strip.left() - 4.0);
        assert_chart_coordinate(low.0.y + low.1.y, strip.bottom());
        let parameter_label = texts
            .iter()
            .find_map(|(text, pos, _)| (*text == "X Parameter").then_some(*pos))
            .unwrap();
        assert_chart_coordinate(parameter_label.x, strip.left() + 4.0);
        assert_chart_coordinate(parameter_label.y, strip.top() + 3.0);
        let name = texts
            .iter()
            .find_map(|(text, pos, size)| (*text == "x-axis").then_some((*pos, *size)))
            .unwrap();
        assert_chart_coordinate(name.0.x + name.1.x / 2.0, strip.left() - 22.0);
        assert_chart_coordinate(name.0.y + name.1.y / 2.0, strip.center().y);
    }

    #[test]
    fn parameter_trials_draw_partial_records_hollow_and_only_complete_best_ring() {
        let ctx = Context::default();
        let strip = Rect::from_min_max(egui::pos2(20.0, 10.0), egui::pos2(180.0, 70.0));
        let bound = Bound {
            name: "x",
            label: "x",
            low: 0.0,
            high: 10.0,
        };
        let mut controller = Controller::try_new(RunConfig::new_with_demo(
            Problem::Rosenbrock,
            SamplerChoice::Tpe,
            SchedulerChoice::Asha,
        ))
        .unwrap();
        controller.start();
        while controller.records().len() < 64 && controller.tick() {}
        let best = controller.best().map(|record| record.number);
        assert!(best.is_some());
        assert!(
            controller
                .records()
                .iter()
                .any(|record| record.outcome != TrialOutcome::Complete)
        );

        let output = crate::run_headless(&ctx, RawInput::default(), |ui| {
            let painter = ui.painter().clone();
            let x = |record: &TrialRecord| {
                20.0 + f32::from(u16::try_from(record.number).unwrap()) * 40.0
            };
            super::paint_param_trials(&painter, strip, &bound, 0, &controller, &x, chart_palette());
        });
        let circles: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::Circle(circle) => Some(circle),
                _ => None,
            })
            .collect();
        let complete_count = controller
            .records()
            .iter()
            .filter(|record| record.outcome == TrialOutcome::Complete)
            .count();
        assert!(
            circles
                .iter()
                .filter(|circle| circle.radius.to_bits() == 2.5_f32.to_bits())
                .count()
                >= controller.records().len()
        );
        assert_eq!(
            circles
                .iter()
                .filter(|circle| {
                    circle.radius.to_bits() == 2.5_f32.to_bits()
                        && circle.fill == egui::Color32::LIGHT_GRAY
                })
                .count(),
            complete_count
        );
        assert_eq!(
            circles
                .iter()
                .filter(|circle| {
                    circle.radius.to_bits() == 2.5_f32.to_bits()
                        && circle.fill == egui::Color32::TRANSPARENT
                })
                .count(),
            controller.records().len() - complete_count
        );
        assert_eq!(
            circles
                .iter()
                .filter(|circle| {
                    circle.radius.to_bits() == 5.5_f32.to_bits()
                        && circle.stroke.color == egui::Color32::RED
                })
                .count(),
            1
        );
    }
}
