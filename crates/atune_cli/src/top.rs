//! `atune top` — a live terminal view of a study, read from its journal.
//!
//! The live viewer — *renders a live study from storage without any server*.
//! It opens the journal **read-only** — no create, no lock — builds a
//! [`StudyReader`] over it, and refreshes on a timer by replacing that handle's
//! hydrated snapshot; a study being written concurrently by an `atune run`
//! therefore just shows its latest observed state. `q` (or `Esc`, or `Ctrl-C`)
//! quits, and terminal resize is handled by the next redraw picking up the new
//! size.
//!
//! # Running it live
//!
//! ```console
//! # In one shell, tune something:
//! $ atune run --study s.atj --trials 200 --parallel 8 --param x='uniform(0,1)' -- ./train --x={x}
//! # In another, watch it:
//! $ atune top --study s.atj
//! ```
//!
//! # Testing without a terminal
//!
//! The rendering is a **pure function** of a [`StudySummary`] — [`render_into`]
//! draws into a [`Buffer`] given only the snapshot and an area, with no
//! `Terminal` and no storage. The tests drive it two ways: straight into a
//! [`Buffer`], and through ratatui's [`TestBackend`](ratatui::backend::TestBackend),
//! then assert the rendered text carries the right counts, the best trial and
//! the recent-trials rows. The live loop is the only part that touches a real
//! terminal, and it is a thin wrapper over the same [`draw`].

use std::io::{self, Stdout};
use std::time::Duration;

use atune::study::{Direction, StudyReader};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Frame;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Stylize as _;
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, BorderType, Paragraph, Sparkline, Widget as _};

use crate::cli::TopArgs;
use crate::common::{self, CliResult};
use crate::summary::{self, StudySummary};

/// The smallest refresh interval the loop honours, in milliseconds. A too-eager
/// timer would replay the journal tail continuously for no visible gain.
const MIN_INTERVAL_MS: u64 = 100;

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

/// Runs `atune top`.
///
/// Opens the study read-only, enters the alternate screen, and drives the
/// refresh loop until the user quits. The terminal is always restored — the
/// [`RawTerminal`] guard leaves raw mode and the alternate screen on drop, so a
/// panic or an error in the loop cannot leave the terminal wedged.
///
/// # Errors
///
/// [`CliError::Usage`](crate::common::CliError::Usage) if the study file is
/// absent or holds no study yet; [`CliError::Io`](crate::common::CliError::Io)
/// on a terminal fault; [`CliError::Atune`](crate::common::CliError::Atune) on a
/// backend fault while re-syncing.
pub(crate) fn top(args: &TopArgs) -> CliResult<()> {
    let mut reader = common::load_study_read_only(&args.study)?;
    let interval = Duration::from_millis(args.interval.max(MIN_INTERVAL_MS));
    let mut guard = RawTerminal::enter()?;
    run_loop(&mut guard.terminal, &mut reader, interval)
}

/// The alternate-screen terminal, restored on drop.
struct RawTerminal {
    /// The ratatui terminal over crossterm.
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl RawTerminal {
    /// Enables raw mode, switches to the alternate screen, and builds the
    /// terminal.
    fn enter() -> CliResult<Self> {
        let mut rollback = TerminalSetupRollback::default();
        enable_raw_mode()?;
        rollback.raw_mode = true;
        // Mark the screen before issuing the command: a short write can leave
        // the terminal in the alternate screen even when `execute!` reports
        // an error, so rollback must always try to leave it.
        rollback.alternate_screen = true;
        crossterm::execute!(io::stdout(), EnterAlternateScreen)?;
        let terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
        rollback.disarm();
        Ok(Self { terminal })
    }
}

/// Best-effort cleanup for setup failures before [`RawTerminal`] exists.
///
/// Raw mode is enabled before the alternate-screen command and terminal
/// construction can fail. Keeping this state in a guard closes that small but
/// user-visible error window without requiring a live terminal in tests.
#[derive(Default)]
struct TerminalSetupRollback {
    raw_mode: bool,
    alternate_screen: bool,
}

impl TerminalSetupRollback {
    fn disarm(&mut self) {
        self.raw_mode = false;
        self.alternate_screen = false;
    }
}

impl Drop for TerminalSetupRollback {
    fn drop(&mut self) {
        if self.raw_mode {
            let _ = disable_raw_mode();
        }
        if self.alternate_screen {
            let _ = crossterm::execute!(io::stdout(), LeaveAlternateScreen);
        }
    }
}

impl Drop for RawTerminal {
    /// Best-effort restore: leave raw mode, leave the alternate screen, show the
    /// cursor. Every step is ignore-on-error because a failing restore must not
    /// panic during unwinding.
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = crossterm::execute!(io::stdout(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

/// The refresh loop: draw the existing snapshot first, then refresh between
/// frames while waiting for input or the timer.
fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    reader: &mut StudyReader,
    interval: Duration,
) -> CliResult<()> {
    let interval_ms = u64::try_from(interval.as_millis()).unwrap_or(u64::MAX);
    run_loop_with_events(reader, interval, event::poll, event::read, |summary| {
        terminal.draw(|frame| draw(frame, summary, interval_ms))?;
        Ok(())
    })
}

/// Runs the observation part of [`run_loop`] with injectable terminal events.
///
/// Keeping event polling and frame drawing as callbacks makes the ordering
/// independently testable: the reader's existing snapshot is drawn first,
/// then a timer event refreshes it before the next frame. Production supplies
/// crossterm's event functions and the real terminal draw callback.
fn run_loop_with_events<Poll, Read, Draw>(
    reader: &mut StudyReader,
    interval: Duration,
    mut poll: Poll,
    mut read: Read,
    mut draw_frame: Draw,
) -> CliResult<()>
where
    Poll: FnMut(Duration) -> io::Result<bool>,
    Read: FnMut() -> io::Result<Event>,
    Draw: FnMut(&StudySummary) -> CliResult<()>,
{
    // `StudyReader::new` already performed the initial read. Render that
    // snapshot as the first frame; refreshing here would immediately read the
    // same state a second time before anything could change.
    let mut summary = StudySummary::from_reader(reader)?;
    loop {
        draw_frame(&summary)?;
        // Block for at most `interval`: a keypress redraws immediately, the
        // timeout redraws with a fresh snapshot. A resize event just falls
        // through and the next `draw` uses the new terminal size.
        if poll(interval)?
            && let Event::Key(key) = read()?
            && key.kind != KeyEventKind::Release
            && is_quit(&key)
        {
            return Ok(());
        }
        reader.refresh()?;
        summary = StudySummary::from_reader(reader)?;
    }
}

/// Whether a key event means "quit": `q`, `Esc`, or `Ctrl-C`.
fn is_quit(key: &KeyEvent) -> bool {
    matches!(key.code, KeyCode::Char('q' | 'Q') | KeyCode::Esc)
        || (key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C')))
}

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
        for (name, param) in trial.params.iter().take(MAX_BEST_PARAMS) {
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
            "no completed trials yet".to_owned()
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
    for trial in summary.pareto_front.iter().take(shown) {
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

/// The recent-trials table: a column header and the tail of the trial list, as
/// many rows as fit.
/// How many rows the growth panel takes: none at all for a closed study, else
/// the newest [`MAX_GROWTH_LINES`] movement lines plus the panel title.
fn growth_height(summary: &StudySummary) -> u16 {
    if summary.growth.is_empty() {
        0
    } else {
        let lines = summary.growth.len().min(MAX_GROWTH_LINES);
        u16::try_from(lines).unwrap_or(u16::MAX).saturating_add(1)
    }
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
    if summary.pending_finalizations.is_empty() {
        0
    } else {
        let lines = summary.pending_finalizations.len().min(MAX_PENDING_LINES);
        u16::try_from(lines).unwrap_or(u16::MAX).saturating_add(1)
    }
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
                summary::state_label(trial.state),
                summary::objective_cell(trial),
                marker,
                summary::params_inline(trial),
            )));
        } else {
            lines.push(Line::from(format!(
                "{:>5}  {:<9}  {:<14}  {}",
                trial.number.get(),
                summary::state_label(trial.state),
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
fn spark_bars(history: &[(u64, f64)], direction: Option<Direction>) -> Vec<u64> {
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
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "up*max_bar is a bounded non-negative value"
            )]
            let height = (up * max_bar).round() as u64;
            1 + height
        })
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact values"
)]
mod tests {
    use super::{
        Event, KeyCode, KeyEvent, KeyModifiers, TerminalSetupRollback, draw, render_into,
        run_loop_with_events, spark_bars,
    };
    use crate::summary::StudySummary;
    use atune::id::{StudyId, TrialId, TrialNumber};
    use atune::space::{Distribution, ParamValue};
    use atune::storage::{
        Cursor, FinalizationIntent, JournalStorage, MemStorage, OutboxEffectKey, OutboxKey,
        OutboxPhase, OutboxRecord, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, Storage,
        StorageSnapshot, TerminalOutcome,
    };
    use atune::study::{Direction, StudyConfig, StudyReader, StudyView};
    use atune::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;
    use ratatui::layout::Rect;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    const STUDY: StudyId = StudyId::new(0);

    /// A real in-memory backend with a counter around its hydrated read seam.
    struct CountingStorage {
        inner: Arc<MemStorage>,
        snapshot_reads: AtomicUsize,
    }

    impl CountingStorage {
        fn new(inner: Arc<MemStorage>) -> Self {
            Self {
                inner,
                snapshot_reads: AtomicUsize::new(0),
            }
        }

        fn snapshot_reads(&self) -> usize {
            self.snapshot_reads.load(Ordering::SeqCst)
        }
    }

    impl Storage for CountingStorage {
        fn create_study(&self, config: StudyConfig) -> atune::Result<StudyId> {
            self.inner.create_study(config)
        }

        fn study_config(&self, study: StudyId) -> atune::Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> atune::Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(
            &self,
            trial: TrialId,
            from: TrialState,
            to: TrialState,
        ) -> atune::Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(
            &self,
            trial: TrialId,
            batch: &[(String, Distribution, ParamValue)],
        ) -> atune::Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> atune::Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> atune::Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> atune::Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> atune::Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> atune::Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: Scope) -> atune::Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn read_snapshot(&self, request: &SnapshotRequest) -> atune::Result<StorageSnapshot> {
            self.snapshot_reads.fetch_add(1, Ordering::SeqCst);
            self.inner.read_snapshot(request)
        }

        fn sync(
            &self,
            study: StudyId,
            cursor: Cursor,
        ) -> atune::Result<(Vec<atune::trial::TrialDelta>, Cursor)> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> atune::Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    /// A trial with a state, an objective value, and one `lr` parameter.
    fn trial(number: u64, state: TrialState, value: Option<f64>, lr: f64) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = state;
        trial.values = value.map(|v| vec![v]);
        trial.params.insert("lr", ParamValue::F64(lr));
        trial.distributions.insert(
            "lr".to_owned(),
            Distribution::float_log(1e-5, 1e-1).unwrap(),
        );
        trial
    }

    /// A known maximizing study: three complete, one running, one pruned, one failed.
    fn demo_summary() -> StudySummary {
        let config = StudyConfig::new("demo")
            .with_seed(42)
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Maximize], None);
        view.upsert(trial(0, TrialState::Complete, Some(100.0), 1e-3));
        view.upsert(trial(1, TrialState::Complete, Some(250.0), 3e-3));
        view.upsert(trial(2, TrialState::Complete, Some(324.77), 5e-3));
        view.upsert(trial(3, TrialState::Running, None, 2e-3));
        let mut pruned = trial(4, TrialState::Pruned, None, 4e-3);
        pruned.intermediates.push((10, vec![50.0]));
        view.upsert(pruned);
        view.upsert(trial(5, TrialState::Failed, None, 9e-3));
        StudySummary::from_view(&config, &view)
    }

    /// The growth panel: hidden for a closed study, shown with the newest
    /// lines and an honest total when a study grew (one line per bound
    /// movement in the live viewer).
    #[test]
    fn growth_panel_shows_newest_movements_and_total() {
        let closed = demo_summary();
        assert_eq!(super::growth_height(&closed), 0, "closed study: no panel");
        let area = Rect::new(0, 0, 80, 24);
        let mut buf = Buffer::empty(area);
        render_into(&mut buf, area, &closed, 1000);
        assert!(
            !buffer_text(&buf).contains("growth"),
            "closed study renders no growth panel"
        );

        let mut grown = demo_summary();
        grown.growth = (0..5)
            .map(|n| format!("after {n} trial(s): `lr` upper bound grew"))
            .collect();
        assert_eq!(
            super::growth_height(&grown),
            5,
            "four newest lines plus the title"
        );
        let mut buf = Buffer::empty(area);
        render_into(&mut buf, area, &grown, 1000);
        let text = buffer_text(&buf);
        assert!(
            text.contains("growth — 5 decision(s)"),
            "the title carries the full count:\n{text}"
        );
        assert!(
            text.contains("after 4 trial(s)") && !text.contains("after 0 trial(s)"),
            "newest shown, oldest elided:\n{text}"
        );
    }

    /// Flattens a rendered buffer to newline-separated rows of its symbols.
    fn buffer_text(buf: &Buffer) -> String {
        let area = buf.area;
        let mut out = String::new();
        for y in area.top()..area.bottom() {
            for x in area.left()..area.right() {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn summary_computes_the_right_counts_and_best() {
        let summary = demo_summary();
        assert_eq!(summary.counts.total, 6);
        assert_eq!(summary.counts.complete, 3);
        assert_eq!(summary.counts.running, 1);
        assert_eq!(summary.counts.pruned, 1);
        assert_eq!(summary.counts.failed, 1);
        // Maximize: best is #2 (324.77); the pruned trial contributes 50.0.
        assert_eq!(summary.best.as_ref().unwrap().number.get(), 2);
        assert_eq!(summary.best_objective_text().as_deref(), Some("324.77"));
        // History is the best-so-far over completed+pruned trials, in number order.
        assert_eq!(
            summary.history,
            vec![(0, 100.0), (1, 250.0), (2, 324.77), (4, 324.77)]
        );
    }

    #[test]
    fn render_into_a_buffer_shows_the_numbers() {
        let summary = demo_summary();
        let area = Rect::new(0, 0, 100, 26);
        let mut buf = Buffer::empty(area);
        render_into(&mut buf, area, &summary, 1000);
        let text = buffer_text(&buf);

        assert!(text.contains("atune top — demo"), "title:\n{text}");
        assert!(text.contains("maximize"), "direction:\n{text}");
        assert!(text.contains("seed: 42"), "seed:\n{text}");
        assert!(text.contains("6 total"), "counts total:\n{text}");
        assert!(text.contains("3 complete"), "counts complete:\n{text}");
        assert!(text.contains("1 running"), "counts running:\n{text}");
        assert!(text.contains("1 pruned"), "counts pruned:\n{text}");
        assert!(text.contains("1 failed"), "counts failed:\n{text}");
        assert!(text.contains("best trial #2"), "best:\n{text}");
        assert!(text.contains("324.77"), "best value:\n{text}");
        assert!(
            text.contains("optimization history"),
            "history title:\n{text}"
        );
        assert!(text.contains("recent trials"), "trials title:\n{text}");
        // The failed trial (#5) is in the recent-trials tail.
        assert!(text.contains("failed"), "trial state:\n{text}");
        assert!(text.contains("q quit"), "footer:\n{text}");
    }

    #[test]
    fn render_through_the_test_backend() {
        let summary = demo_summary();
        let mut terminal = Terminal::new(TestBackend::new(100, 26)).unwrap();
        terminal.draw(|frame| draw(frame, &summary, 500)).unwrap();
        let text = buffer_text(terminal.backend().buffer());
        assert!(text.contains("atune top — demo"));
        assert!(text.contains("best trial #2"));
        assert!(text.contains("3 complete"));
        assert!(text.contains("refresh 500ms"));
    }

    #[test]
    fn first_frame_uses_initial_hydration_and_first_timer_refreshes_once() {
        let config = StudyConfig::new("counted")
            .with_directions([Direction::Minimize])
            .unwrap();
        let inner = Arc::new(MemStorage::new());
        let study = inner.create_study(config).unwrap();
        let storage = Arc::new(CountingStorage::new(Arc::clone(&inner)));
        let mut reader = StudyReader::new(storage.clone(), study).unwrap();
        assert_eq!(
            storage.snapshot_reads(),
            1,
            "reader construction performs the one intended initial hydration"
        );

        let mut poll_calls = 0;
        let mut read_calls = 0;
        let mut frames = Vec::new();
        run_loop_with_events(
            &mut reader,
            Duration::from_millis(1),
            |duration| {
                assert_eq!(duration, Duration::from_millis(1));
                poll_calls += 1;
                Ok(poll_calls == 2)
            },
            || {
                read_calls += 1;
                Ok(Event::Key(KeyEvent::new(
                    KeyCode::Char('q'),
                    KeyModifiers::NONE,
                )))
            },
            |summary| {
                frames.push((storage.snapshot_reads(), summary.counts.total));
                if frames.len() == 1 {
                    inner.create_trial(study, None).unwrap();
                }
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(frames, [(1, 0), (2, 1)]);
        assert_eq!(poll_calls, 2, "one timeout then one quit event");
        assert_eq!(read_calls, 1, "only the quit poll reads a key event");
        assert_eq!(
            storage.snapshot_reads(),
            2,
            "the first timer causes exactly one refresh; quit causes none"
        );
    }

    #[test]
    fn render_labels_best_effort_observation() {
        let mut summary = demo_summary();
        summary.consistency = SnapshotConsistency::BestEffort;
        let area = Rect::new(0, 0, 100, 26);
        let mut buf = Buffer::empty(area);
        render_into(&mut buf, area, &summary, 1000);
        assert!(buffer_text(&buf).contains("consistency: BestEffort"));
    }

    #[test]
    fn constrained_best_and_pending_state_reach_the_tui() {
        let mut summary = crate::summary::constrained_fixture();
        assert_eq!(
            summary.best.as_ref().map(|trial| trial.number.get()),
            Some(1)
        );
        let key = OutboxKey::new(TrialId::new(1), atune::id::WorkerId::new(7), 3);
        summary.pending_finalizations.push(OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![10.0]),
            phase: OutboxPhase::Effects,
            intent: FinalizationIntent::default(),
            completed_effects: vec![OutboxEffectKey::new(key, 11)],
        });

        let area = Rect::new(0, 0, 120, 40);
        let mut buf = Buffer::empty(area);
        render_into(&mut buf, area, &summary, 1000);
        let text = buffer_text(&buf);
        assert!(
            text.contains("best trial #1"),
            "feasible trial wins:\n{text}"
        );
        assert!(
            text.contains("pending finalizations — 1") && text.contains("phase Effects"),
            "pending outbox is data, not work:\n{text}"
        );
    }

    #[test]
    fn multi_objective_top_lists_the_canonical_constrained_front() {
        let config = StudyConfig::new("multi-constrained")
            .with_directions([Direction::Minimize, Direction::Minimize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Minimize], None);
        let cases = [
            (0, vec![0.0, 0.0], vec![5.0]),
            (1, vec![9.0, 1.0], vec![1.0]),
            (2, vec![1.0, 9.0], vec![1.0]),
            (3, vec![2.0, 2.0], vec![2.0]),
            (4, vec![0.0, 0.0], Vec::new()),
        ];
        for (number, values, constraints) in cases {
            let mut trial = trial(number, TrialState::Complete, None, 0.5);
            trial.values = Some(values);
            trial.constraints = constraints;
            view.upsert(trial);
        }
        let summary = StudySummary::from_view(&config, &view);
        let area = Rect::new(0, 0, 120, 40);
        let mut buf = Buffer::empty(area);
        render_into(&mut buf, area, &summary, 1000);
        let text = buffer_text(&buf);
        let front = text
            .split_once("pareto front")
            .and_then(|(_, rest)| {
                rest.split_once("optimization history")
                    .map(|(front, _)| front)
            })
            .expect("top renders a Pareto section before history");
        assert!(front.contains("2 trial(s)"), "front count:\n{front}");
        assert!(
            front.contains("#1") && front.contains("#2"),
            "front rows:\n{front}"
        );
        assert!(
            front.find("#1") < front.find("#2"),
            "front rows stay in trial-number order:\n{front}"
        );
    }

    fn canonical_reader(name: &str) -> (tempfile::TempDir, StudyReader) {
        let temp = tempfile::tempdir().unwrap();
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../atune_core/tests/fixtures/canonical")
            .join(name);
        let copy = temp.path().join(name);
        std::fs::copy(&source, &copy).unwrap();
        let storage = Arc::new(JournalStorage::open_read_only(&copy).unwrap());
        let reader =
            StudyReader::new(Arc::clone(&storage) as Arc<dyn Storage>, StudyId::new(0)).unwrap();
        (temp, reader)
    }

    #[test]
    fn canonical_shared_fixtures_reach_the_top_model() {
        let (_single_temp, single) = canonical_reader("single.atj");
        let single_summary = StudySummary::from_reader(&single).unwrap();
        assert_eq!(single_summary.counts.total, 45);
        assert_eq!(single_summary.counts.complete, 44);
        assert_eq!(
            single_summary.best.as_ref().map(|trial| trial.number.get()),
            Some(1)
        );

        let single_area = Rect::new(0, 0, 120, 40);
        let mut single_buffer = Buffer::empty(single_area);
        render_into(&mut single_buffer, single_area, &single_summary, 1000);
        let single_text = buffer_text(&single_buffer);
        assert!(single_text.contains("best trial #1"), "{single_text}");
        assert!(single_text.contains("45 total") && single_text.contains("44 complete"));

        let (_multi_temp, multi) = canonical_reader("multi.atj");
        let multi_summary = StudySummary::from_reader(&multi).unwrap();
        assert!(multi_summary.best.is_none());
        assert_eq!(
            multi_summary
                .pareto_front
                .iter()
                .map(|trial| trial.number.get())
                .collect::<Vec<_>>(),
            vec![1, 2]
        );

        let multi_area = Rect::new(0, 0, 120, 40);
        let mut multi_buffer = Buffer::empty(multi_area);
        render_into(&mut multi_buffer, multi_area, &multi_summary, 1000);
        let multi_text = buffer_text(&multi_buffer);
        let front = multi_text
            .split_once("pareto front")
            .and_then(|(_, rest)| {
                rest.split_once("optimization history")
                    .map(|(front, _)| front)
            })
            .expect("top renders the canonical front before history");
        assert!(front.contains("2 trial(s)"));
        assert!(front.contains("#1") && front.contains("#2"));
        assert!(front.find("#1") < front.find("#2"));
    }

    #[test]
    fn terminal_setup_rollback_is_armed_until_setup_finishes() {
        let mut rollback = TerminalSetupRollback {
            raw_mode: true,
            alternate_screen: true,
        };
        rollback.disarm();
        assert!(!rollback.raw_mode && !rollback.alternate_screen);
    }

    #[test]
    fn tiny_area_does_not_panic() {
        let summary = demo_summary();
        for (w, h) in [(0, 0), (1, 1), (2, 2), (4, 3), (10, 5)] {
            let area = Rect::new(0, 0, w, h);
            let mut buf = Buffer::empty(area);
            render_into(&mut buf, area, &summary, 1000);
        }
    }

    #[test]
    fn empty_study_renders_cleanly() {
        let config = StudyConfig::new("empty").with_seed(1);
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let summary = StudySummary::from_view(&config, &view);
        assert_eq!(summary.counts.total, 0);
        assert!(summary.best.is_none());
        assert_eq!(summary.history, [] as [(u64, f64); 0]);

        let area = Rect::new(0, 0, 80, 20);
        let mut buf = Buffer::empty(area);
        render_into(&mut buf, area, &summary, 1000);
        let text = buffer_text(&buf);
        assert!(text.contains("no completed trials yet"), "{text}");
        assert!(text.contains("no history yet"), "{text}");
    }

    #[test]
    fn spark_bars_rise_toward_the_optimum() {
        // Maximize: an improving curve → non-decreasing bars, best is tallest.
        let hist = vec![(0, 1.0), (1, 5.0), (2, 9.0)];
        let bars = spark_bars(&hist, Some(Direction::Maximize));
        assert_eq!(bars.len(), 3);
        assert!(bars[0] <= bars[1] && bars[1] <= bars[2]);
        assert_eq!(bars[2], 100, "the incumbent best is a full bar");

        // Minimize: a decreasing best-so-far is still improvement → rising bars.
        let hist = vec![(0, 9.0), (1, 5.0), (2, 1.0)];
        let bars = spark_bars(&hist, Some(Direction::Minimize));
        assert!(bars[0] <= bars[1] && bars[1] <= bars[2]);
        assert_eq!(bars[2], 100);

        // Degenerate cases: flat, empty, and directionless.
        assert_eq!(
            spark_bars(&[(0, 3.0), (1, 3.0)], Some(Direction::Minimize)),
            vec![50, 50]
        );
        assert_eq!(spark_bars(&[], Some(Direction::Maximize)), [] as [u64; 0]);
        assert_eq!(spark_bars(&hist, None), [] as [u64; 0]);
    }

    /// A tiny use of `BTreeMap` to keep the import honest if the trial builder
    /// changes; asserts the demo distributions are present.
    #[test]
    fn demo_trials_carry_their_distribution() {
        let summary = demo_summary();
        let best = summary.best.unwrap();
        let dists: &BTreeMap<String, Distribution> = &best.distributions;
        assert!(dists.contains_key("lr"));
    }
}
