//! The stateless paint helpers the panels share: textures, titles, axes,
//! color bars, contours, trial markers, the cart-pole, and the mapping
//! between plot points and parameters.

use egui::epaint::TextShape;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, TextureHandle};

use super::{BEST, CMAES, Colors, FunctionMap, LEARNER_SMOOTHING, MAP_LEFT, ModelPicture};
use crate::belief::{self, ModelMap};
use crate::cartpole;
use crate::controller::{SearchDistribution, TrialOutcome, TrialRecord};
use crate::heatmap::{self, Field, Ramp, Raster, Shaded};
use crate::model_job::ModelRaster;
use crate::problem::{Bound, Problem};
use core::f32::consts;
use egui::{ColorImage, RichText, StrokeKind, TextureOptions, Ui};

/// CMA-ES's search distribution: its mean, and the ellipses one (solid) and
/// two (dashed) standard deviations around it.
pub(super) fn paint_distribution(painter: &Painter, plot: Rect, distribution: &SearchDistribution) {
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
pub(super) fn picture(
    ctx: &egui::Context,
    problem: &Problem,
    map: ModelMap,
    raster: ModelRaster,
    function_range: Option<(f64, f64)>,
) -> ModelPicture {
    let points = raster.points;
    let field = Field {
        size: raster.size,
        values: raster.values,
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
        belief: None,
        points,
        texture: upload(ctx, "model-map", &raster),
        contours,
        marker,
    }
}

pub(super) fn upload(ctx: &egui::Context, name: &str, raster: &Raster) -> TextureHandle {
    let rgba: Vec<u8> = raster
        .pixels
        .iter()
        .flat_map(|[r, g, b]| [*r, *g, *b, 255])
        .collect();
    let image = ColorImage::from_rgba_unmultiplied([raster.size, raster.size], &rgba);
    ctx.load_texture(name, image, TextureOptions::LINEAR)
}

/// Builds a finished function heatmap: texture, range and contours.
pub(super) fn function_map(ctx: &egui::Context, problem: &Problem, shaded: &Shaded) -> FunctionMap {
    let range = shaded.field.range();
    let raster = shaded.field.colorize(range.0, range.1, Ramp::Value);
    let texture = upload(ctx, "function-map", &raster);
    // A learner's cells are noisy training runs: its contours follow a
    // lightly smoothed copy, its colors the raw cells.
    let levels = heatmap::contour_levels(range.0, range.1);
    let contours = if problem.is_learner() {
        shaded.field.smoothed(LEARNER_SMOOTHING).contours(&levels)
    } else {
        shaded.field.contours(&levels)
    };
    FunctionMap {
        problem: problem.clone(),
        texture,
        min_value: shaded.min_value,
        max_value: shaded.max_value,
        range,
        contours,
    }
}

/// A non-map panel's title and subtitle at its top left, as the chart's.
pub(super) fn panel_titles(
    painter: &Painter,
    area: Rect,
    title: &str,
    subtitle: &str,
    palette: Colors,
) {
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
}

/// The cart on its rail and the pole on the cart, at `state` (or the rail
/// alone), to scale: the rail's end posts are the ±2.4 m limits, with a tick
/// every metre, and the drawing is as large as the scene allows.
#[expect(
    clippy::cast_possible_truncation,
    reason = "cart positions and angles within the episode's limits fit f32"
)]
pub(super) fn paint_cartpole(
    painter: &Painter,
    scene: Rect,
    state: Option<&cartpole::State>,
    palette: Colors,
) {
    const CART_WIDTH: f32 = 0.5;
    const CART_HEIGHT: f32 = 0.25;
    const WHEEL: f32 = 0.07;
    let limit = cartpole::X_LIMIT as f32;
    let pole = 2.0 * cartpole::HALF_LENGTH as f32;
    let ground = scene.bottom() - 14.0;
    let room = (ground - scene.top() - 4.0).max(1.0);
    let scale = ((scene.width() - 16.0) / (2.0 * limit))
        .min(room / (pole + CART_HEIGHT + 2.0 * WHEEL))
        .max(1.0);
    let centre = scene.center().x;
    let (left, right) = (centre - limit * scale, centre + limit * scale);
    painter.rect_filled(
        Rect::from_min_max(egui::pos2(left, ground), egui::pos2(right, ground + 3.0)),
        1.5,
        palette.grid,
    );
    for x in [left, right] {
        painter.rect_filled(
            Rect::from_min_max(
                egui::pos2(x - 1.5, ground - 14.0),
                egui::pos2(x + 1.5, ground + 3.0),
            ),
            1.0,
            palette.weak,
        );
    }
    for metre in -2_i8..=2 {
        let x = centre + f32::from(metre) * scale;
        painter.line_segment(
            [egui::pos2(x, ground + 5.0), egui::pos2(x, ground + 10.0)],
            Stroke::new(1.0, palette.weak),
        );
    }
    let Some(&[x, _, theta, _]) = state else {
        return;
    };
    let cart_x = centre + x as f32 * scale;
    let wheel = (WHEEL * scale).max(2.5);
    let body = Rect::from_min_max(
        egui::pos2(
            cart_x - 0.5 * CART_WIDTH * scale,
            ground - 2.0 * wheel - CART_HEIGHT * scale,
        ),
        egui::pos2(cart_x + 0.5 * CART_WIDTH * scale, ground - 2.0 * wheel),
    );
    painter.rect_filled(body, 4.0, palette.line);
    for side in [-0.3, 0.3] {
        let hub = egui::pos2(cart_x + side * CART_WIDTH * scale, ground - wheel);
        painter.circle_filled(hub, wheel, palette.text);
        painter.circle_filled(hub, 0.4 * wheel, palette.empty);
    }
    let pivot = egui::pos2(cart_x, body.top());
    let theta = theta as f32;
    let tip = pivot + egui::vec2(theta.sin(), -theta.cos()) * pole * scale;
    let thickness = (0.06 * scale).max(3.0);
    painter.line_segment([pivot, tip], Stroke::new(thickness, BEST));
    painter.circle_filled(tip, 0.5 * thickness, BEST);
    painter.circle_filled(pivot, 0.9 * thickness, palette.text);
    painter.circle_filled(pivot, 0.4 * thickness, palette.empty);
}

/// A panel's title and subtitle above its plot.
pub(super) fn titles(
    painter: &Painter,
    area: Rect,
    plot: Rect,
    title: &str,
    subtitle: &str,
    palette: Colors,
) {
    let left = plot.left().min(area.left() + MAP_LEFT);
    painter.text(
        egui::pos2(left, area.top() + 2.0),
        Align2::LEFT_TOP,
        title,
        FontId::proportional(14.0),
        palette.text,
    );
    painter.text(
        egui::pos2(left, area.top() + 19.0),
        Align2::LEFT_TOP,
        subtitle,
        FontId::proportional(11.0),
        palette.weak,
    );
}

/// The plot's frame, tick labels at both ends and the centre of each axis,
/// and the axis names. An axis with a label (`CartPole`'s) prints the label
/// centred along it, the y label turned upright, in place of the centre tick.
pub(super) fn frame_and_axes(painter: &Painter, plot: Rect, problem: &Problem, palette: Colors) {
    painter.rect_stroke(
        plot,
        0.0,
        Stroke::new(1.0, palette.weak),
        StrokeKind::Outside,
    );
    let small = FontId::proportional(11.0);
    let [bx, by] = problem.bounds() else {
        return;
    };
    let named_x = bx.label != bx.name;
    let named_y = by.label != by.name;
    x_axis_ticks(painter, plot, bx, named_x, &small, palette);
    y_axis_ticks(painter, plot, by, named_y, &small, palette);
    x_axis_name(painter, plot, bx.label, named_x, &small, palette);
    y_axis_name(painter, plot, by.label, named_y, small, palette);
}

fn x_axis_ticks(
    painter: &Painter,
    plot: Rect,
    bound: &Bound,
    named: bool,
    small: &FontId,
    palette: Colors,
) {
    for (t, text, align) in [
        (0.0, format!("{}", bound.low), Align2::LEFT_TOP),
        (0.5, super::tick(bound.low, bound.high), Align2::CENTER_TOP),
        (1.0, format!("{}", bound.high), Align2::RIGHT_TOP),
    ] {
        if named && t > 0.0 && t < 1.0 {
            continue;
        }
        let x = plot.left() + plot.width() * t;
        painter.text(
            egui::pos2(x, plot.bottom() + 4.0),
            align,
            text,
            small.clone(),
            palette.weak,
        );
    }
}

fn y_axis_ticks(
    painter: &Painter,
    plot: Rect,
    bound: &Bound,
    named: bool,
    small: &FontId,
    palette: Colors,
) {
    for (t, text, align) in [
        (0.0, format!("{}", bound.low), Align2::RIGHT_BOTTOM),
        (
            0.5,
            super::tick(bound.low, bound.high),
            Align2::RIGHT_CENTER,
        ),
        (1.0, format!("{}", bound.high), Align2::RIGHT_TOP),
    ] {
        if named && t > 0.0 && t < 1.0 {
            continue;
        }
        let y = plot.bottom() - plot.height() * t;
        painter.text(
            egui::pos2(plot.left() - 4.0, y),
            align,
            text,
            small.clone(),
            palette.weak,
        );
    }
}

fn x_axis_name(
    painter: &Painter,
    plot: Rect,
    label: &str,
    named: bool,
    small: &FontId,
    palette: Colors,
) {
    if named {
        painter.text(
            egui::pos2(plot.center().x, plot.bottom() + 4.0),
            Align2::CENTER_TOP,
            label,
            small.clone(),
            palette.text,
        );
    } else {
        painter.text(
            egui::pos2(plot.center().x + 14.0, plot.bottom() + 4.0),
            Align2::LEFT_TOP,
            "x",
            small.clone(),
            palette.text,
        );
    }
}

fn y_axis_name(
    painter: &Painter,
    plot: Rect,
    label: &str,
    named: bool,
    small: FontId,
    palette: Colors,
) {
    if named {
        // Turned a quarter counterclockwise about its top-left corner, the
        // text reads upwards with its top edge at that corner's x.
        let galley = painter.layout_no_wrap(label.to_owned(), small, palette.text);
        let size = galley.size();
        let corner = egui::pos2(plot.left() - 6.0 - size.y, plot.center().y + 0.5 * size.x);
        painter.add(TextShape::new(corner, galley, palette.text).with_angle(-consts::FRAC_PI_2));
    } else {
        painter.text(
            egui::pos2(plot.left() - 4.0, plot.center().y - 14.0),
            Align2::RIGHT_CENTER,
            "y",
            small,
            palette.text,
        );
    }
}

/// A vertical color bar right of the plot, dark at the bottom.
#[expect(clippy::cast_precision_loss, reason = "a few dozen bands")]
pub(super) fn colorbar(painter: &Painter, plot: Rect, ramp: Ramp) {
    const BANDS: usize = 48;
    let bar = Rect::from_min_max(
        egui::pos2(plot.right() + 8.0, plot.top()),
        egui::pos2(plot.right() + 16.0, plot.bottom()),
    );
    let band = bar.height() / BANDS as f32;
    for index in 0..BANDS {
        let [r, g, b] = ramp.color((index as f64 + 0.5) / BANDS as f64);
        let bottom = bar.bottom() - band * index as f32;
        painter.rect_filled(
            Rect::from_min_max(
                egui::pos2(bar.left(), bottom - band - 0.5),
                egui::pos2(bar.right(), bottom),
            ),
            0.0,
            Color32::from_rgb(r, g, b),
        );
    }
}

pub(super) fn paint_contours(
    painter: &Painter,
    plot: Rect,
    segments: &[[[f64; 2]; 2]],
    color: Color32,
) {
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
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "an alpha in [110, 255] from trial positions"
)]
pub(super) fn paint_trials(
    painter: &Painter,
    records: &[TrialRecord],
    to_screen: impl Fn(&[f64]) -> Option<Pos2>,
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

pub(super) fn screen_mapper(problem: &Problem, plot: Rect) -> impl Fn(&[f64]) -> Option<Pos2> {
    let problem = problem.clone();
    move |params: &[f64]| {
        heatmap::unit_point(&problem, params).map(|[u, v]| unit_to_screen(plot, u, v))
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "unit-square coordinates fit f32 screen space"
)]
pub(super) fn unit_to_screen(plot: Rect, u: f64, v: f64) -> Pos2 {
    egui::pos2(
        plot.left() + plot.width() * u as f32,
        plot.bottom() - plot.height() * v as f32,
    )
}

/// The parameter point under a screen position, clamped into the box.
pub(super) fn pointer_params(problem: &Problem, plot: Rect, pos: Pos2) -> Option<[f64; 2]> {
    heatmap::param_point(
        problem,
        [
            f64::from((pos.x - plot.left()) / plot.width()),
            f64::from((plot.bottom() - pos.y) / plot.height()),
        ],
    )
}

/// The newest trial within 8 points of `pointer`, nearest first.
pub(super) fn nearest<'a>(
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

pub(super) fn trial_lines(problem: &Problem, record: &TrialRecord) -> Vec<String> {
    let at = problem
        .bounds()
        .iter()
        .zip(&record.params)
        .map(|(bound, value)| format!("{} = {value:.4}", bound.label))
        .collect::<Vec<_>>()
        .join(", ");
    vec![
        format!("Trial {} · {}", record.number, record.outcome_text()),
        at,
        format!("value = {:.4}", record.value),
    ]
}

/// A point's coordinates as the tooltip names them: `x` and `y`, or a
/// learner's parameter labels.
pub(super) fn point_line(problem: &Problem, [x, y]: [f64; 2]) -> String {
    match problem.bounds() {
        [bx, by] => format!("{} = {x:.3}, {} = {y:.3}", bx.label, by.label),
        _ => format!("x = {x:.3}, y = {y:.3}"),
    }
}

/// A model map's text for `problem`: a learner's heatmap shows the mean
/// shortfall over training, not an `f(x, y)`.
pub(super) fn learner_text(problem: &Problem, text: &str) -> String {
    if problem.is_learner() {
        text.replace("predicted f(x, y)", "predicted value")
            .replace("f(x, y)", "the heatmap")
    } else {
        text.to_owned()
    }
}

/// What the tooltip calls the function's value at a point.
pub(super) const fn value_name(problem: &Problem) -> &'static str {
    if problem.is_learner() {
        "mean shortfall over training"
    } else {
        "f(x, y)"
    }
}

pub(super) fn tooltip(ui: &mut Ui, lines: &[String]) {
    for line in lines {
        ui.label(RichText::new(line).size(12.0));
    }
}

pub(super) fn cross(painter: &Painter, centre: Pos2, arm: f32, stroke: Stroke) {
    painter.line_segment(
        [centre - egui::vec2(arm, 0.0), centre + egui::vec2(arm, 0.0)],
        stroke,
    );
    painter.line_segment(
        [centre - egui::vec2(0.0, arm), centre + egui::vec2(0.0, arm)],
        stroke,
    );
}

/// A diamond outlined in black and white, legible on every ramp.
pub(super) fn diamond(painter: &Painter, centre: Pos2, radius: f32) {
    let points = vec![
        centre + egui::vec2(0.0, -radius),
        centre + egui::vec2(radius, 0.0),
        centre + egui::vec2(0.0, radius),
        centre + egui::vec2(-radius, 0.0),
    ];
    painter.add(Shape::closed_line(
        points.clone(),
        Stroke::new(4.0, Color32::BLACK),
    ));
    painter.add(Shape::closed_line(points, Stroke::new(2.0, Color32::WHITE)));
}

#[cfg(test)]
mod tests {
    use super::frame_and_axes;
    use crate::app::session::palette;
    use crate::problem::Problem;
    use egui::epaint::Shape;
    use egui::{Pos2, RawInput, Rect, Vec2};

    #[test]
    fn named_axes_paint_endpoint_ticks_and_centered_axis_names() {
        let ctx = egui::Context::default();
        let plot = Rect::from_min_size(Pos2::new(100.0, 80.0), Vec2::new(200.0, 160.0));
        let output = crate::run_headless(
            &ctx,
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(500.0, 400.0))),
                ..Default::default()
            },
            |ui| {
                let painter = ui.painter();
                frame_and_axes(
                    painter,
                    plot,
                    &Problem::Cartpole,
                    palette(egui::Theme::Dark),
                );
            },
        );
        let texts: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|clipped| match &clipped.shape {
                Shape::Text(text) => Some((text.galley.text().to_owned(), text.pos)),
                _ => None,
            })
            .collect();

        let count = |label: &str| texts.iter().filter(|(text, _)| text == label).count();
        assert_eq!(count("-2.5"), 2, "both axes retain their low endpoint tick");
        assert_eq!(count("0"), 2, "both axes retain their high endpoint tick");
        assert!(texts.iter().any(|(text, _)| text == "log10 step size"));
        assert!(texts.iter().any(|(text, _)| text == "log10 noise"));

        let midpoint = super::super::tick(-2.5, 0.0);
        assert!(!texts.iter().any(|(text, _)| text == &midpoint));
    }
}
