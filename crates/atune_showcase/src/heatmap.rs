//! Pure geometry for the demo's maps: sampled value grids, their color ramps
//! and contour lines, and the mapping from parameter space to the unit
//! square.
//!
//! No window or GPU is involved, so every function is unit tested on the host.

use crate::problem::{Bound, Problem};

/// The function heatmap's resolution per axis.
pub const GRID: usize = 128;

/// A learner problem's heatmap resolution per axis. Each cell is a whole
/// fixed-seed training run, so the grid is coarse and is sampled a few cells
/// per frame ([`Sampling`]).
pub const LEARNER_GRID: usize = 49;

/// The heatmap resolution per axis for `problem`.
#[must_use]
pub const fn grid(problem: &Problem) -> usize {
    if problem.is_learner() {
        LEARNER_GRID
    } else {
        GRID
    }
}

/// How many contour levels a map draws, evenly spaced between its lowest and
/// highest shade.
pub const CONTOURS: usize = 9;

/// A `size × size` grid of scalar values at pixel centres, row-major from the
/// top (high `y`) row.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    /// Values per side.
    pub size: usize,
    /// `size * size` values.
    pub values: Vec<f64>,
}

impl Field {
    /// Samples `f` at the pixel centres of the unit square.
    pub fn sample(size: usize, mut f: impl FnMut([f64; 2]) -> f64) -> Self {
        let mut values = Vec::with_capacity(size * size);
        for row in 0..size {
            values.extend(Self::row(size, row, &mut f));
        }
        Self { size, values }
    }

    /// One row of [`Self::sample`]: row 0 is the top of the image (`v` near
    /// 1).
    #[expect(
        clippy::cast_precision_loss,
        reason = "grid indices are at most a few hundred"
    )]
    pub fn row(size: usize, row: usize, mut f: impl FnMut([f64; 2]) -> f64) -> Vec<f64> {
        let v = 1.0 - (row as f64 + 0.5) / size as f64;
        (0..size)
            .map(|col| f([(col as f64 + 0.5) / size as f64, v]))
            .collect()
    }

    /// The lowest and highest finite value, or `(0, 0)` for none.
    #[must_use]
    pub fn range(&self) -> (f64, f64) {
        let (lo, hi) = self
            .values
            .iter()
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(*v), hi.max(*v))
            });
        if lo <= hi { (lo, hi) } else { (0.0, 0.0) }
    }

    /// The unit-square centre of the cell holding the lowest finite value
    /// (the first on a tie).
    #[must_use]
    pub fn argmin(&self) -> Option<[f64; 2]> {
        self.extreme(|a, b| a < b)
    }

    /// The unit-square centre of the cell holding the highest finite value
    /// (the first on a tie).
    #[must_use]
    pub fn argmax(&self) -> Option<[f64; 2]> {
        self.extreme(|a, b| a > b)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "grid indices are at most a few hundred"
    )]
    fn extreme(&self, better: impl Fn(f64, f64) -> bool) -> Option<[f64; 2]> {
        let mut found: Option<(usize, f64)> = None;
        let values = self.values.iter().copied().enumerate();
        for (index, value) in values {
            if value.is_finite() && found.is_none_or(|(_, kept)| better(value, kept)) {
                found = Some((index, value));
            }
        }
        let size = self.size.max(1) as f64;
        found.map(|(index, _)| {
            let (row, col) = (index / self.size, index % self.size);
            [(col as f64 + 0.5) / size, 1.0 - (row as f64 + 0.5) / size]
        })
    }

    /// The field blurred `passes` times by the 3 × 3 binomial kernel
    /// `[1 2 1]ᵀ[1 2 1] / 16`, each finite cell renormalized over its finite
    /// neighbours inside the grid; a non-finite cell stays a gap. A
    /// learner's contour lines follow this copy, so they trace the
    /// landscape's trend instead of ringing every noisy cell; its colors
    /// stay the raw cells.
    #[must_use]
    pub fn smoothed(&self, passes: usize) -> Self {
        let n = self.size;
        let mut values = self.values.clone();
        if values.len() != n * n {
            return self.clone();
        }
        for _ in 0..passes {
            let source = values.clone();
            for row in 0..n {
                for col in 0..n {
                    if let Some(value) = smooth_cell(&source, n, row, col) {
                        values[row * n + col] = value;
                    }
                }
            }
        }
        Self { size: n, values }
    }

    /// Colors the field on `ramp`, mapping `low` to its start and `high` to
    /// its end (clamped outside).
    #[must_use]
    pub fn colorize(&self, low: f64, high: f64, ramp: Ramp) -> Raster {
        let span = (high - low).max(f64::MIN_POSITIVE);
        Raster {
            size: self.size,
            pixels: self
                .values
                .iter()
                .map(|value| ramp.color((value - low) / span))
                .collect(),
        }
    }

    /// Contour segments at each of `levels`, in unit-square coordinates, by
    /// marching squares between pixel centres. A saddle cell is resolved by
    /// its centre value.
    #[must_use]
    pub fn contours(&self, levels: &[f64]) -> Vec<[[f64; 2]; 2]> {
        let n = self.size;
        let mut segments = Vec::new();
        if n < 2 || self.values.len() != n * n {
            return segments;
        }
        let at = |row: usize, col: usize| self.values[row * n + col];
        for &level in levels {
            for row in 0..n - 1 {
                for col in 0..n - 1 {
                    // Corners clockwise from the top left.
                    let corners = [
                        at(row, col),
                        at(row, col + 1),
                        at(row + 1, col + 1),
                        at(row + 1, col),
                    ];
                    if corners.iter().any(|v| !v.is_finite()) {
                        continue;
                    }
                    append_contour_cell(n, row, col, level, corners, &mut segments);
                }
            }
        }
        segments
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "grid indices are at most a few hundred"
)]
fn append_contour_cell(
    size: usize,
    row: usize,
    col: usize,
    level: f64,
    corners: [f64; 4],
    segments: &mut Vec<[[f64; 2]; 2]>,
) {
    let case = corners.iter().enumerate().fold(0_u8, |case, (bit, value)| {
        case | (u8::from(*value > level) << bit)
    });
    if case == 0 || case == 15 {
        return;
    }
    let size = size as f64;
    let (row, col) = (row as f64, col as f64);
    let unit = |row: f64, col: f64| [(col + 0.5) / size, 1.0 - (row + 0.5) / size];
    let cross = |a: f64, b: f64| {
        let t = (level - a) / (b - a);
        if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.5
        }
    };
    let top = unit(row, col + cross(corners[0], corners[1]));
    let right = unit(row + cross(corners[1], corners[2]), col + 1.0);
    let bottom = unit(row + 1.0, col + cross(corners[3], corners[2]));
    let left = unit(row + cross(corners[0], corners[3]), col);
    let centre_above = matches!(case, 5 | 10) && corners.iter().sum::<f64>() / 4.0 > level;
    append_contour_segments(case, [top, right, bottom, left], centre_above, segments);
}

fn append_contour_segments(
    case: u8,
    [top, right, bottom, left]: [[f64; 2]; 4],
    centre_above: bool,
    segments: &mut Vec<[[f64; 2]; 2]>,
) {
    // Saddles: two opposite corners above the level. If
    // the centre sides with them, the region above joins
    // across the cell and each line cuts off one of the
    // corners below.
    match case {
        1 | 14 => segments.push([left, top]),
        2 | 13 => segments.push([top, right]),
        3 | 12 => segments.push([left, right]),
        4 | 11 => segments.push([right, bottom]),
        6 | 9 => segments.push([top, bottom]),
        7 | 8 => segments.push([left, bottom]),
        _ => append_saddle(case, [top, right, bottom, left], centre_above, segments),
    }
}

fn append_saddle(
    case: u8,
    [top, right, bottom, left]: [[f64; 2]; 4],
    centre_above: bool,
    segments: &mut Vec<[[f64; 2]; 2]>,
) {
    // Case 5: top left and bottom right above.
    if (case == 5) == centre_above {
        segments.push([top, right]);
        segments.push([left, bottom]);
    } else {
        segments.push([left, top]);
        segments.push([right, bottom]);
    }
}

fn smooth_cell(source: &[f64], size: usize, row: usize, col: usize) -> Option<f64> {
    if !source[row * size + col].is_finite() {
        return None;
    }
    let (mut sum, mut weight) = (0.0, 0.0);
    for (dr, wr) in [(-1_isize, 1.0), (0, 2.0), (1, 1.0)] {
        for (dc, wc) in [(-1_isize, 1.0), (0, 2.0), (1, 1.0)] {
            let (Some(r), Some(c)) = (row.checked_add_signed(dr), col.checked_add_signed(dc))
            else {
                continue;
            };
            if r >= size || c >= size {
                continue;
            }
            let value = source[r * size + c];
            if value.is_finite() {
                sum += wr * wc * value;
                weight += wr * wc;
            }
        }
    }
    (weight > 0.0).then_some(sum / weight)
}

/// [`CONTOURS`] levels evenly spaced strictly between `low` and `high`.
#[must_use]
#[expect(clippy::cast_precision_loss, reason = "a handful of levels")]
pub fn contour_levels(low: f64, high: f64) -> Vec<f64> {
    (1..=CONTOURS)
        .map(|k| low + (high - low) * k as f64 / (CONTOURS + 1) as f64)
        .collect()
}

/// A `size × size` grid of RGB pixels, row-major from the top (high `y`) row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raster {
    /// Pixels per side.
    pub size: usize,
    /// `size * size` RGB triples.
    pub pixels: Vec<[u8; 3]>,
}

/// A function's heatmap values: [`Problem::shade`] of the function at pixel
/// centres, plus the lowest and highest raw value sampled.
#[derive(Debug, Clone, PartialEq)]
pub struct Shaded {
    /// The shaded values.
    pub field: Field,
    /// The lowest raw value sampled.
    pub min_value: f64,
    /// The highest raw value sampled.
    pub max_value: f64,
}

/// Samples a two-parameter problem at pixel centres and shades the values
/// (see [`raster`]); `None` for a problem without exactly two parameters.
#[must_use]
pub fn shaded(problem: &Problem, size: usize) -> Option<Shaded> {
    let mut sampling = Sampling::new(problem, size)?;
    while sampling.step() {}
    sampling.finish()
}

/// A [`shaded`] heatmap sampled one cell at a time, row by row from the top,
/// for a problem whose every evaluation is expensive.
///
/// The caller spreads the cells over frames and shows [`Self::partial`]
/// meanwhile. The finished result is the one [`shaded`] returns, bit for bit.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    problem: Problem,
    bounds: [Bound; 2],
    size: usize,
    values: Vec<f64>,
    min_value: f64,
    max_value: f64,
}

impl Sampling {
    /// A `size × size` sampling of `problem` with no cell done; `None` for a
    /// problem without exactly two parameters.
    #[must_use]
    pub fn new(problem: &Problem, size: usize) -> Option<Self> {
        let [bx, by] = match problem.bounds() {
            [bx, by] => [*bx, *by],
            _ => return None,
        };
        Some(Self {
            problem: problem.clone(),
            bounds: [bx, by],
            size,
            values: Vec::with_capacity(size * size),
            min_value: f64::INFINITY,
            max_value: f64::NEG_INFINITY,
        })
    }

    /// The problem being sampled.
    #[must_use]
    pub const fn problem(&self) -> &Problem {
        &self.problem
    }

    /// How many cells are done.
    #[must_use]
    pub fn done(&self) -> usize {
        self.values.len()
    }

    /// How many cells there are.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.size * self.size
    }

    /// Samples the next cell. Returns whether one was left to sample.
    #[expect(
        clippy::cast_precision_loss,
        reason = "grid indices are at most a few hundred"
    )]
    pub fn step(&mut self) -> bool {
        let index = self.values.len();
        if index >= self.total() {
            return false;
        }
        let (row, col) = (index / self.size, index % self.size);
        let size = self.size as f64;
        let u = (col as f64 + 0.5) / size;
        let v = 1.0 - (row as f64 + 0.5) / size;
        let [bx, by] = self.bounds;
        let value = self.problem.evaluate(&[lerp(bx, u), lerp(by, v)]);
        self.min_value = self.min_value.min(value);
        self.max_value = self.max_value.max(value);
        self.values.push(self.problem.shade(value));
        true
    }

    /// The shaded cells so far, every cell not yet sampled NaN.
    #[must_use]
    pub fn partial(&self) -> Field {
        let mut values = self.values.clone();
        values.resize(self.total(), f64::NAN);
        Field {
            size: self.size,
            values,
        }
    }

    /// The finished heatmap, or `None` while cells remain.
    #[must_use]
    pub fn finish(self) -> Option<Shaded> {
        let finished = self.values.len() == self.total();
        finished.then_some(Shaded {
            field: Field {
                size: self.size,
                values: self.values,
            },
            min_value: self.min_value,
            max_value: self.max_value,
        })
    }
}

/// Samples a two-parameter problem at pixel centres and colors the values.
///
/// Values are compressed with [`Problem::shade`] before color mapping, so the
/// shallow basins near the optimum stay distinguishable from the high ridges
/// at the box edges. A problem without exactly two parameters yields an
/// empty raster.
#[must_use]
pub fn raster(problem: &Problem, size: usize) -> Raster {
    shaded(problem, size).map_or(
        Raster {
            size: 0,
            pixels: Vec::new(),
        },
        |shaded| {
            let (lo, hi) = shaded.field.range();
            shaded.field.colorize(lo, hi, Ramp::Value)
        },
    )
}

/// A color ramp, dark to light.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ramp {
    /// Function values and predictions (viridis stops): low values are dark.
    Value,
    /// Uncertainty: dark blue to white.
    Deviation,
    /// Expected improvement (inferno stops): promising points are bright.
    Improvement,
}

impl Ramp {
    /// The ramp's color at `t` in `[0, 1]`, clamped outside it.
    #[must_use]
    pub fn color(self, t: f64) -> [u8; 3] {
        match self {
            Self::Value => color(t),
            Self::Deviation => interpolate(
                &[
                    [12.0, 22.0, 48.0],
                    [32.0, 70.0, 130.0],
                    [70.0, 140.0, 190.0],
                    [160.0, 205.0, 225.0],
                    [250.0, 250.0, 245.0],
                ],
                t,
            ),
            Self::Improvement => interpolate(
                &[
                    [0.0, 0.0, 4.0],
                    [87.0, 16.0, 110.0],
                    [188.0, 55.0, 84.0],
                    [249.0, 142.0, 9.0],
                    [252.0, 255.0, 164.0],
                ],
                t,
            ),
        }
    }
}

/// A perceptually ordered dark-to-light color ramp (viridis stops), `t` in
/// `[0, 1]` and clamped outside it. Low values are dark.
#[must_use]
pub fn color(t: f64) -> [u8; 3] {
    interpolate(
        &[
            [68.0, 1.0, 84.0],
            [59.0, 82.0, 139.0],
            [33.0, 145.0, 140.0],
            [94.0, 201.0, 98.0],
            [253.0, 231.0, 37.0],
        ],
        t,
    )
}

/// Linear interpolation between five evenly spaced color stops, `t` clamped
/// into `[0, 1]` (a non-finite `t` is 0).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "`t` is clamped to [0, 1] and channels to [0, 255] before each cast"
)]
fn interpolate(stops: &[[f64; 3]; 5], t: f64) -> [u8; 3] {
    let t = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let scaled = t * (stops.len() - 1) as f64;
    let index = (scaled.floor() as usize).min(stops.len() - 2);
    let frac = scaled - index as f64;
    let (a, b) = (stops[index], stops[index + 1]);
    let channel = |i: usize| (a[i] + (b[i] - a[i]) * frac).round().clamp(0.0, 255.0) as u8;
    [channel(0), channel(1), channel(2)]
}

/// Maps a parameter point into the unit square: `(0, 0)` is the bottom-left
/// corner of the box, `(1, 1)` the top-right. Returns `None` for a point with
/// the wrong dimension.
#[must_use]
pub fn unit_point(problem: &Problem, params: &[f64]) -> Option<[f64; 2]> {
    match (problem.bounds(), params) {
        ([bx, by], [x, y]) => Some([unlerp(*bx, *x), unlerp(*by, *y)]),
        _ => None,
    }
}

/// Maps a unit-square point back into the box, clamped to it: the inverse of
/// [`unit_point`]. Returns `None` for a problem without two parameters.
#[must_use]
pub fn param_point(problem: &Problem, unit: [f64; 2]) -> Option<[f64; 2]> {
    match problem.bounds() {
        [bx, by] => Some([
            lerp(*bx, unit[0].clamp(0.0, 1.0)),
            lerp(*by, unit[1].clamp(0.0, 1.0)),
        ]),
        _ => None,
    }
}

fn lerp(bound: Bound, t: f64) -> f64 {
    bound.low + (bound.high - bound.low) * t
}

fn unlerp(bound: Bound, value: f64) -> f64 {
    ((value - bound.low) / (bound.high - bound.low)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::{CONTOURS, Field, GRID, LEARNER_GRID, Ramp, Sampling};
    use crate::cartpole;
    use crate::problem::Problem;

    #[test]
    fn a_field_samples_pixel_centres_top_row_first() {
        let field = Field::sample(4, |[u, v]| u + 10.0 * v);
        assert_eq!(field.values.len(), 16);
        // Top-left pixel centre is (0.125, 0.875).
        assert!((field.values[0] - (0.125 + 8.75)).abs() < 1e-12);
        assert!((field.values[15] - (0.875 + 1.25)).abs() < 1e-12);
        assert_eq!(field.argmin(), Some([0.125, 0.125]));
        assert_eq!(field.argmax(), Some([0.875, 0.875]));
        let (lo, hi) = field.range();
        assert!((lo - 1.375).abs() < 1e-12 && (hi - 9.625).abs() < 1e-12);
        assert_eq!(
            Field {
                size: 1,
                values: vec![f64::NAN]
            }
            .range(),
            (0.0, 0.0)
        );
    }

    #[test]
    fn contours_of_a_ramp_are_straight_lines_at_their_level() {
        // f = u: each level is the vertical line u = level.
        let field = Field::sample(16, |[u, _]| u);
        for level in [0.3, 0.5, 0.71] {
            let segments = field.contours(&[level]);
            assert_eq!(segments.len(), 15, "one segment per row of cells");
            for [a, b] in segments {
                assert!((a[0] - level).abs() < 1e-9 && (b[0] - level).abs() < 1e-9);
            }
        }
        // Outside the sampled range there is no line.
        assert_eq!(field.contours(&[2.0]), Vec::<[[f64; 2]; 2]>::new());
    }

    #[test]
    fn contour_cells_use_the_right_and_left_edges_and_strict_corner_levels() {
        let level = 0.5;
        let right_corner = Field {
            size: 2,
            values: vec![0.0, 1.0, 0.0, 0.0],
        };
        assert_eq!(
            right_corner.contours(&[level]),
            vec![[[0.5, 0.75], [0.75, 0.5]]]
        );

        let left_corner = Field {
            size: 2,
            values: vec![1.0, 0.25, 0.0, 0.0],
        };
        assert_eq!(
            left_corner.contours(&[level]),
            vec![[[0.25, 0.5], [0.583_333_333_333_333_3, 0.75]]]
        );

        let on_level_corner = Field {
            size: 2,
            values: vec![level, 0.0, 0.0, 1.0],
        };
        assert_eq!(
            on_level_corner.contours(&[level]),
            vec![[[0.75, 0.5], [0.5, 0.25]]]
        );
    }

    #[test]
    fn a_saddle_whose_centre_equals_the_level_takes_the_below_branch() {
        let field = Field {
            size: 2,
            values: vec![1.0, 0.0, 0.0, 1.0],
        };
        assert_eq!(
            field.contours(&[0.5]),
            vec![[[0.25, 0.5], [0.5, 0.75]], [[0.75, 0.5], [0.5, 0.25]],]
        );
    }

    #[test]
    fn a_bowl_has_closed_round_contours() {
        let field = Field::sample(64, |[u, v]| (u - 0.5).powi(2) + (v - 0.5).powi(2));
        let segments = field.contours(&[0.04]);
        assert!(segments.len() > 20);
        for [a, b] in segments {
            for p in [a, b] {
                let r = ((p[0] - 0.5).powi(2) + (p[1] - 0.5).powi(2)).sqrt();
                assert!((r - 0.2).abs() < 0.01, "{p:?} at radius {r}");
            }
        }
    }

    #[test]
    fn contour_levels_are_evenly_inside_the_range() {
        let levels = super::contour_levels(0.0, 10.0);
        assert_eq!(levels.len(), CONTOURS);
        assert!((levels[0] - 1.0).abs() < 1e-12 && (levels[CONTOURS - 1] - 9.0).abs() < 1e-12);
    }

    #[test]
    fn the_shaded_function_keeps_its_raw_range() {
        let shaded = super::shaded(&Problem::Rastrigin, 32).unwrap();
        // Pixel centres miss the origin, so the lowest sample is a little
        // above the minimum.
        assert!(
            shaded.min_value > 0.0 && shaded.min_value < 15.0,
            "{}",
            shaded.min_value
        );
        assert!(shaded.max_value > 70.0 && shaded.max_value <= Problem::Rastrigin.ceiling());
        assert!(super::shaded(&Problem::ShiftedQuadratic, 8).is_none());
    }

    #[test]
    fn every_ramp_runs_dark_to_light() {
        let brightness = |p: [u8; 3]| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]);
        for ramp in [Ramp::Value, Ramp::Deviation, Ramp::Improvement] {
            let mut last = 0;
            for step in 0..=10 {
                let shade = brightness(ramp.color(f64::from(step) / 10.0));
                assert!(shade >= last, "{ramp:?} at {step}");
                last = shade;
            }
        }
    }

    #[test]
    fn rastrigin_raster_is_darkest_at_the_centre() {
        let raster = super::raster(&Problem::Rastrigin, GRID);
        assert_eq!(raster.size, GRID);
        assert_eq!(raster.pixels.len(), GRID * GRID);
        let brightness = |p: [u8; 3]| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]);
        let darkest = raster
            .pixels
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| brightness(**p))
            .map(|(index, _)| (index / GRID, index % GRID));
        // The four pixels around the origin are the closest samples.
        let centre = [GRID / 2 - 1, GRID / 2];
        assert!(
            darkest.is_some_and(|(r, c)| centre.contains(&r) && centre.contains(&c)),
            "{darkest:?}"
        );
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "unit-square coordinates scaled to a 128-pixel grid"
    )]
    fn every_shown_raster_is_darkest_next_to_a_minimizer() {
        let brightness = |p: [u8; 3]| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]);
        for problem in Problem::SHOWN {
            let raster = super::raster(&problem, GRID);
            assert_eq!(raster.pixels.len(), GRID * GRID);
            let darkest = brightness(
                raster
                    .pixels
                    .iter()
                    .copied()
                    .min_by_key(|p| brightness(*p))
                    .unwrap_or_default(),
            );
            assert_eq!(darkest, brightness(super::color(0.0)), "{problem:?}");
            // Every minimizer's pixel is within a few shades of the darkest.
            for minimizer in problem.minimizers() {
                let [u, v] = super::unit_point(&problem, minimizer).unwrap_or_default();
                let col = ((u * GRID as f64) as usize).min(GRID - 1);
                let row = (((1.0 - v) * GRID as f64) as usize).min(GRID - 1);
                let shade = brightness(raster.pixels[row * GRID + col]);
                assert!(
                    shade <= darkest + 60,
                    "{problem:?} {minimizer:?}: {shade} vs {darkest}"
                );
            }
        }
    }

    #[test]
    fn a_one_dimensional_problem_has_no_raster() {
        assert_eq!(
            super::raster(&Problem::ShiftedQuadratic, 8).pixels,
            Vec::<[u8; 3]>::new()
        );
        assert_eq!(super::unit_point(&Problem::ShiftedQuadratic, &[0.0]), None);
    }

    #[test]
    fn color_ramp_endpoints_and_clamping() {
        assert_eq!(super::color(0.0), [68, 1, 84]);
        assert_eq!(super::color(1.0), [253, 231, 37]);
        assert_eq!(super::color(-3.0), super::color(0.0));
        assert_eq!(super::color(7.0), super::color(1.0));
        assert_eq!(super::color(f64::NAN), super::color(0.0));
    }

    /// The learner's landscape fills a cell at a time, top row first, each
    /// cell the fixed-seed training run at its centre, and finishes as
    /// [`shaded`] would.
    #[test]
    fn smoothing_keeps_constants_and_spreads_a_spike() {
        let flat = Field {
            size: 4,
            values: vec![3.0; 16],
        };
        assert_eq!(flat.smoothed(2), flat);
        let mut values = vec![0.0; 25];
        values[12] = 16.0;
        values[4] = f64::NAN;
        let spike = Field { size: 5, values };
        let bits = |field: &Field| field.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&spike.smoothed(0)), bits(&spike));
        let once = spike.smoothed(1);
        assert_eq!(once.values[12].to_bits(), 4.0_f64.to_bits());
        assert_eq!(once.values[7].to_bits(), 2.0_f64.to_bits());
        assert_eq!(once.values[6].to_bits(), 1.0_f64.to_bits());
        assert!(once.values[4].is_nan(), "a gap stays a gap");
        assert_eq!(once.values[3].to_bits(), 0.0_f64.to_bits());
        assert_eq!(once.values[24].to_bits(), 0.0_f64.to_bits());
        let twice = spike.smoothed(2);
        assert!(twice.values[12] < once.values[12] && twice.values[24] > 0.0);
    }

    #[test]
    fn a_sampling_fills_cell_by_cell_and_finishes_as_shaded() {
        assert_eq!(super::grid(&Problem::Cartpole), LEARNER_GRID);
        assert_eq!(super::grid(&Problem::Ackley), GRID);
        let problem = Problem::Cartpole;
        let mut sampling = Sampling::new(&problem, 3).unwrap();
        assert_eq!((sampling.done(), sampling.total()), (0, 9));
        assert!(sampling.step() && sampling.step());
        let partial = sampling.partial();
        assert_eq!(partial.values.len(), 9);
        assert!(partial.values[2..].iter().all(|v| v.is_nan()));
        // The top-left cell: the first column's and the last row's centres.
        let &[bx, by] = problem.bounds() else {
            panic!("two-dimensional");
        };
        let value =
            cartpole::objective(super::lerp(bx, 0.5 / 3.0), super::lerp(by, 1.0 - 0.5 / 3.0));
        assert_eq!(partial.values[0].to_bits(), problem.shade(value).to_bits());
        assert_eq!(sampling.clone().finish(), None);
        while sampling.step() {}
        assert!(!sampling.step());
        assert_eq!(sampling.finish(), super::shaded(&problem, 3));
        assert_eq!(Sampling::new(&Problem::ShiftedQuadratic, 3), None);
    }

    #[test]
    fn param_point_inverts_unit_point() {
        let problem = Problem::Rosenbrock;
        for point in [[-2.0, -1.0], [2.0, 3.0], [0.5, 1.25]] {
            let unit = super::unit_point(&problem, &point).unwrap();
            let back = super::param_point(&problem, unit).unwrap();
            assert!((back[0] - point[0]).abs() < 1e-12 && (back[1] - point[1]).abs() < 1e-12);
        }
        assert_eq!(super::param_point(&problem, [-1.0, 2.0]), Some([-2.0, 3.0]));
        assert_eq!(
            super::param_point(&Problem::ShiftedQuadratic, [0.5, 0.5]),
            None
        );
    }

    #[test]
    fn unit_point_maps_the_box_corners() {
        assert_eq!(
            super::unit_point(&Problem::Rastrigin, &[-5.12, -5.12]),
            Some([0.0, 0.0])
        );
        assert_eq!(
            super::unit_point(&Problem::Rastrigin, &[5.12, 5.12]),
            Some([1.0, 1.0])
        );
        assert_eq!(
            super::unit_point(&Problem::Rastrigin, &[0.0, 0.0]),
            Some([0.5, 0.5])
        );
    }
}
