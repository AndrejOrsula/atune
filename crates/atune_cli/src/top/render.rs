//! The `top` view's rendering: a pure function of a [`StudySummary`] drawn
//! into a ratatui [`Buffer`], with no terminal and no storage.

use atune::study::Direction;
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Stylize as _;
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, BorderType, Paragraph, Sparkline, Widget as _};

use crate::common;
use crate::summary::{self, StudySummary};

/// How many of the best trial's parameters the best block lists before it
/// summarizes the rest as `… N more`.
const MAX_BEST_PARAMS: usize = 8;

/// How many Pareto-front rows the best block lists before it summarizes the
/// rest as `… N more`.
const MAX_PARETO_LINES: usize = 6;

/// The bar-height scale the optimization-history sparkline normalizes to.
const SPARK_SCALE: u32 = 100;

/// How many bound-movement lines the growth panel shows before eliding the
/// oldest (the panel title always carries the full count).
const MAX_GROWTH_LINES: usize = 4;

/// Draws one frame of the study into the terminal's back buffer.
///
/// A thin wrapper over [`render_into`], which is where the whole layout lives so
/// that it can be tested without a terminal.
pub(crate) fn draw(frame: &mut Frame<'_>, summary: &StudySummary, interval_ms: u64) {
    let area = frame.area();
    render_into(frame.buffer_mut(), area, summary, interval_ms);
}

/// Renders the whole `top` view into `buf` over `area` — the pure, testable core.
///
/// The layout is a bordered frame around stacked regions: the header
/// (direction/seed and the per-state counts), the best trial and its parameters
/// or multi-objective Pareto front,
/// the optimization-history sparkline, growth and pending-finalization panels,
/// the recent-trials table, and a footer hint. Every region clips to its area,
/// so an arbitrarily small terminal renders a prefix rather than panicking.
pub(crate) fn render_into(buf: &mut Buffer, area: Rect, summary: &StudySummary, interval_ms: u64) {
    if area.width < 3 || area.height < 3 {
        return;
    }
    let outer = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(format!(" atune top — {} ", summary.name));
    let inner = outer.inner(area);
    outer.render(area, buf);

    let chunks = Layout::vertical([
        Constraint::Length(2),                       // header
        Constraint::Length(best_height(summary)),    // best trial + params
        Constraint::Length(3),                       // optimization history
        Constraint::Length(growth_height(summary)),  // bound movements (0 when closed)
        Constraint::Length(pending_height(summary)), // pending finalizations
        Constraint::Min(2),                          // recent trials
        Constraint::Length(1),                       // footer
    ])
    .split(inner);

    render_header(buf, chunks[0], summary);
    render_best(buf, chunks[1], summary);
    render_history(buf, chunks[2], summary);
    render_growth(buf, chunks[3], summary);
    render_pending(buf, chunks[4], summary);
    render_trials(buf, chunks[5], summary);
    render_footer(buf, chunks[6], interval_ms);
}

/// The header: one line of study metadata, one line of per-state counts.
fn render_header(buf: &mut Buffer, area: Rect, summary: &StudySummary) {
    let mut meta = format!(
        "direction: {}   seed: {}   unit: {}   consistency: {:?}",
        summary.direction_label(),
        summary.seed,
        summary.resource_unit,
        summary.consistency,
    );
    if let Some(names) = &summary.metric_names {
        meta.push_str("   metrics: ");
        meta.push_str(&names.join(", "));
    }

    let c = summary.counts;
    let mut parts = vec![
        format!("{} total", c.total),
        format!("{} complete", c.complete),
        format!("{} running", c.running),
        format!("{} pruned", c.pruned),
        format!("{} failed", c.failed),
    ];
    if c.waiting > 0 {
        parts.push(format!("{} waiting", c.waiting));
    }
    if c.paused > 0 {
        parts.push(format!("{} paused", c.paused));
    }
    let counts = format!("trials: {}", parts.join(" · "));

    let text = Text::from(vec![Line::from(meta), Line::from(counts)]);
    Paragraph::new(text).render(area, buf);
}

/// How tall the best-trial region needs to be: one headline plus one line per
/// listed parameter (capped, with a `… N more` line when it overflows).
fn best_height(summary: &StudySummary) -> u16 {
    if summary.is_multi_objective() {
        if summary.pareto_front.is_empty() {
            return 1;
        }
        let shown = summary.pareto_front.len().min(MAX_PARETO_LINES);
        let overflow = usize::from(summary.pareto_front.len() > MAX_PARETO_LINES);
        return 2 + u16::try_from(shown + overflow).unwrap_or(u16::MAX);
    }
    let Some(trial) = &summary.best else {
        return 1;
    };
    let shown = trial.params.len().min(MAX_BEST_PARAMS);
    let overflow = usize::from(trial.params.len() > MAX_BEST_PARAMS);
    1 + u16::try_from(shown + overflow).unwrap_or(u16::MAX)
}

/// The best trial and its parameters, or a reason there is none.
fn render_best(buf: &mut Buffer, area: Rect, summary: &StudySummary) {
    let mut lines = Vec::new();
    if let Some(trial) = &summary.best {
        let value = summary
            .best_objective_text()
            .unwrap_or_else(|| "—".to_owned());
        lines.push(Line::from(
            Span::raw(format!("best trial #{}   f = {value}", trial.number.get())).bold(),
        ));
        let best_params = trial.params.iter().take(MAX_BEST_PARAMS);
        for (name, param) in best_params {
            lines.push(Line::from(format!(
                "  {name} = {}",
                common::render_value(trial.distributions.get(name), param)
            )));
        }
        let extra = trial.params.len().saturating_sub(MAX_BEST_PARAMS);
        if extra > 0 {
            lines.push(Line::from(format!("  … {extra} more")));
        }
    } else {
        lines.push(Line::from(if summary.is_multi_objective() {
            format!(
                "multi-objective study ({} objectives) — no single best; see the trials",
                summary.directions.len()
            )
        } else {
            summary::no_best_reason(summary.counts.complete > 0).to_owned()
        }));
        if summary.is_multi_objective() && !summary.pareto_front.is_empty() {
            render_pareto_lines(&mut lines, summary);
        }
    }
    Paragraph::new(Text::from(lines)).render(area, buf);
}

/// Adds the canonical Pareto front to the multi-objective best block. The
/// front is already constrained and number ordered by [`StudySummary`].
fn render_pareto_lines(lines: &mut Vec<Line<'static>>, summary: &StudySummary) {
    let qualifier = if summary.pareto_front_is_least_violating() {
        " (least-violating; no feasible trial)"
    } else {
        ""
    };
    lines.push(Line::from(
        format!(
            "pareto front — {} trial(s){qualifier}",
            summary.pareto_front.len()
        )
        .bold()
        .cyan(),
    ));
    let shown = summary.pareto_front.len().min(MAX_PARETO_LINES);
    let shown_trials = summary.pareto_front.iter().take(shown);
    for trial in shown_trials {
        lines.push(Line::from(format!(
            "  #{}   {}",
            trial.number.get(),
            summary::objective_cell(trial)
        )));
    }
    let extra = summary.pareto_front.len().saturating_sub(shown);
    if extra > 0 {
        lines.push(Line::from(format!("  … {extra} more")));
    }
}

/// The optimization-history sparkline (best value so far), oriented so that
/// improvement rises left to right.
fn render_history(buf: &mut Buffer, area: Rect, summary: &StudySummary) {
    let rows = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).split(area);
    Paragraph::new(Line::from(
        Span::raw("optimization history (best-so-far)").bold(),
    ))
    .render(rows[0], buf);

    let bars = spark_bars(&summary.history, summary.directions.first().copied());
    if bars.is_empty() {
        Paragraph::new(Line::from("no history yet".dim())).render(rows[1], buf);
    } else {
        Sparkline::default()
            .data(&bars)
            .max(u64::from(SPARK_SCALE))
            .render(rows[1], buf);
    }
}

/// How many rows an optional capped list panel takes: `0` when empty, else
/// `count.min(cap)` item lines plus one title row.
fn height_for_items(count: usize, cap: usize) -> u16 {
    if count == 0 {
        0
    } else {
        let lines = count.min(cap);
        u16::try_from(lines).unwrap_or(u16::MAX).saturating_add(1)
    }
}

/// The recent-trials table: a column header and the tail of the trial list, as
/// many rows as fit.
/// How many rows the growth panel takes: none at all for a closed study, else
/// the newest [`MAX_GROWTH_LINES`] movement lines plus the panel title.
pub(super) fn growth_height(summary: &StudySummary) -> u16 {
    height_for_items(summary.growth.len(), MAX_GROWTH_LINES)
}

/// The bound-movement record: one line per
/// growth decision, newest last, elided from the front when there are more
/// than fit — the title carries the full count so elision is visible.
fn render_growth(buf: &mut Buffer, area: Rect, summary: &StudySummary) {
    if summary.growth.is_empty() || area.height == 0 {
        return;
    }
    let total = summary.growth.len();
    let shown = total.min(MAX_GROWTH_LINES);
    let mut lines = vec![Line::from(
        format!("growth — {total} decision(s)").bold().cyan(),
    )];
    for text in &summary.growth[total - shown..] {
        lines.push(Line::from(text.as_str()));
    }
    Paragraph::new(Text::from(lines)).render(area, buf);
}

/// How tall the pending-finalization panel needs to be. The live view keeps
/// the newest records when a study has an unusually large recovery backlog;
/// the title still carries the full count.
const MAX_PENDING_LINES: usize = 4;

fn pending_height(summary: &StudySummary) -> u16 {
    height_for_items(summary.pending_finalizations.len(), MAX_PENDING_LINES)
}

/// Renders pending terminal finalizations as data. This panel never advances
/// an outbox or invokes recovery.
fn render_pending(buf: &mut Buffer, area: Rect, summary: &StudySummary) {
    if summary.pending_finalizations.is_empty() || area.height == 0 {
        return;
    }
    let total = summary.pending_finalizations.len();
    let shown = total.min(MAX_PENDING_LINES);
    let mut lines = vec![Line::from(
        format!("pending finalizations — {total}").bold().yellow(),
    )];
    for record in &summary.pending_finalizations[total - shown..] {
        lines.push(Line::from(summary::pending_finalization_text(record)));
    }
    Paragraph::new(Text::from(lines)).render(area, buf);
}

fn render_trials(buf: &mut Buffer, area: Rect, summary: &StudySummary) {
    let rows = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).split(area);
    Paragraph::new(Line::from(Span::raw("recent trials").bold())).render(rows[0], buf);

    let body = rows[1];
    let capacity = body.height as usize;
    if capacity == 0 {
        return;
    }
    let mut lines = Vec::with_capacity(capacity);
    let multi_objective = summary.is_multi_objective();
    let header = if multi_objective {
        format!(
            "{:>5}  {:<9}  {:<14}  {:<6}  params",
            "#", "state", "objective", "front"
        )
    } else {
        format!("{:>5}  {:<9}  {:<14}  params", "#", "state", "objective")
    };
    lines.push(Line::from(Span::raw(header).dim()));
    // The tail: the most recent trials are the interesting ones for a live view.
    let data_rows = capacity.saturating_sub(1);
    let start = summary.trials.len().saturating_sub(data_rows);
    for trial in &summary.trials[start..] {
        if multi_objective {
            let marker = if summary.is_on_pareto_front(trial.number.get()) {
                "front"
            } else {
                ""
            };
            lines.push(Line::from(format!(
                "{:>5}  {:<9}  {:<14}  {:<6}  {}",
                trial.number.get(),
                trial.state.as_str(),
                summary::objective_cell(trial),
                marker,
                summary::params_inline(trial),
            )));
        } else {
            lines.push(Line::from(format!(
                "{:>5}  {:<9}  {:<14}  {}",
                trial.number.get(),
                trial.state.as_str(),
                summary::objective_cell(trial),
                summary::params_inline(trial),
            )));
        }
    }
    Paragraph::new(Text::from(lines)).render(body, buf);
}

/// The footer hint line.
fn render_footer(buf: &mut Buffer, area: Rect, interval_ms: u64) {
    Paragraph::new(Line::from(
        Span::raw(format!(
            "q quit · refresh {interval_ms}ms · read-only viewer"
        ))
        .dim(),
    ))
    .render(area, buf);
}

/// Maps the best-value-so-far curve to sparkline bar heights in `[1, SPARK_SCALE]`,
/// oriented so that a better objective is a taller bar — improvement therefore
/// always rises left to right, whichever direction the study optimizes.
///
/// A flat or degenerate curve renders as a mid-height flat line; an empty or
/// direction-less curve renders no bars (the caller shows "no history yet").
pub(super) fn spark_bars(history: &[(u64, f64)], direction: Option<Direction>) -> Vec<u64> {
    let Some(direction) = direction else {
        return Vec::new();
    };
    if history.is_empty() {
        return Vec::new();
    }
    let (min, max) = history
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(_, v)| {
            (lo.min(v), hi.max(v))
        });
    // The degeneracy test is on the span's *sign*, not on an absolute
    // `f64::EPSILON`: an epsilon is a threshold on the span's value rather than
    // on its significance, so it flattened any small-magnitude curve — a loss
    // around `1e-20`, say — however much it actually varied.
    if !(min.is_finite() && max.is_finite()) || max <= min {
        return vec![u64::from(SPARK_SCALE) / 2; history.len()];
    }
    // `up ∈ [0, 1]`, so `up * max_bar ∈ [0, SPARK_SCALE - 1]` — a small,
    // non-negative height (`f64::from(u32)` is lossless, no precision cast).
    let max_bar = f64::from(SPARK_SCALE - 1);
    history
        .iter()
        .map(|&(_, v)| {
            // The shared helper rather than `(v - min) / (max - min)`: it
            // centres a degenerate span, which is what the removed epsilon
            // early-out did, and it survives a span too wide to subtract. See
            // `summary::norm`.
            let frac = summary::norm(v, min, max);
            // Minimize: a lower value is better, so invert to make it a taller bar.
            let up = match direction {
                Direction::Maximize => frac,
                Direction::Minimize => 1.0 - frac,
            };
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "up*max_bar is a bounded non-negative value"
            )]
            let height = (up * max_bar).round() as u64;
            1 + height
        })
        .collect()
}
