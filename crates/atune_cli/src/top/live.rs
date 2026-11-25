//! Terminal setup and refresh loop for the live `top` view.

use std::io::{self, Stdout};
use std::time::{Duration, Instant};

use crate::cli::TopArgs;
use crate::common::{self, CliResult};
use crate::summary::StudySummary;
use atune::study::StudyReader;
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::{Terminal, crossterm};

/// The smallest refresh interval the loop honours, in milliseconds. A too-eager
/// timer would replay the journal tail continuously for no visible gain.
const MIN_INTERVAL_MS: u64 = 100;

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
    let mut reader = common::load_study_read_only(&args.study, &args.journal)?;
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
        terminal::enable_raw_mode()?;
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
            let _ = terminal::disable_raw_mode();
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
        let _ = terminal::disable_raw_mode();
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
        terminal.draw(|frame| super::render::draw(frame, summary, interval_ms))?;
        Ok(())
    })
}

/// Runs the observation part of [`run_loop`] with injectable terminal events.
///
/// Keeping event polling and frame drawing as callbacks makes the ordering
/// independently testable: the reader's existing snapshot is drawn first,
/// an input event redraws it unchanged, and a timer event refreshes it before
/// the next frame. Production supplies crossterm's event functions and the
/// real terminal draw callback.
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
    // `StudyReader::try_new` already performed the initial read. Render that
    // snapshot as the first frame; refreshing here would immediately read the
    // same state a second time before anything could change.
    let mut summary = StudySummary::from_reader(reader)?;
    let mut next_refresh = Instant::now().checked_add(interval);
    loop {
        draw_frame(&summary)?;
        // Block until the next refresh is due. An input event redraws the
        // same snapshot (a resize's next draw uses the new terminal size);
        // only the deadline does storage work, and because it is a
        // deadline rather than a fresh `interval` per poll, steady input
        // cannot postpone the refresh.
        let remaining =
            next_refresh.map_or(interval, |at| at.saturating_duration_since(Instant::now()));
        match poll_event(remaining, &mut poll, &mut read)? {
            PollEvent::Quit => return Ok(()),
            PollEvent::Input => continue,
            PollEvent::Refresh => {}
        }
        summary = refresh_summary(reader, interval, &mut next_refresh)?;
    }
}

fn refresh_summary(
    reader: &mut StudyReader,
    interval: Duration,
    next_refresh: &mut Option<Instant>,
) -> CliResult<StudySummary> {
    reader.refresh()?;
    *next_refresh = Instant::now().checked_add(interval);
    // A full rebuild, not a fold: `refresh` is itself a full hydrated
    // `StudySnapshot::read` and exposes no changed-trial delta, so an
    // exact fold would need a new snapshot seam, and would save only work
    // linear in the trials that read already walked.
    StudySummary::from_reader(reader)
}

enum PollEvent {
    Quit,
    Input,
    Refresh,
}

fn poll_event<Poll, Read>(
    remaining: Duration,
    poll: &mut Poll,
    read: &mut Read,
) -> CliResult<PollEvent>
where
    Poll: FnMut(Duration) -> io::Result<bool>,
    Read: FnMut() -> io::Result<Event>,
{
    if remaining.is_zero() || !poll(remaining)? {
        return Ok(PollEvent::Refresh);
    }
    let Event::Key(key) = read()? else {
        return Ok(PollEvent::Input);
    };
    if key.kind != KeyEventKind::Release && is_quit(&key) {
        Ok(PollEvent::Quit)
    } else {
        Ok(PollEvent::Input)
    }
}

/// Whether a key event means "quit": `q`, `Esc`, or `Ctrl-C`.
fn is_quit(key: &KeyEvent) -> bool {
    matches!(key.code, KeyCode::Char('q' | 'Q') | KeyCode::Esc)
        || (key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C')))
}

#[cfg(test)]
mod tests {
    use super::TerminalSetupRollback;
    use crate::summary::{self, StudySummary};
    use atune::id::{StudyId, TrialId, TrialNumber, WorkerId};
    use atune::space::{Distribution, ParamValue};
    use atune::storage::{
        Cursor, FinalizationIntent, JournalStorage, MemStorage, OutboxEffectKey, OutboxKey,
        OutboxPhase, OutboxRecord, ParamWrite, Scope, SnapshotConsistency, SnapshotRequest,
        StateBlob, Storage, StorageSnapshot, SyncPage, TerminalOutcome,
    };
    use atune::study::{Direction, StudyConfig, StudyReader, StudyView};
    use atune::trial::{FrozenTrial, Intermediate, TrialRecord, TrialState, TrialTemplate};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;
    use ratatui::crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
    use ratatui::layout::Rect;
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use std::{fs, thread};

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
        fn create_study(&self, cfg: StudyConfig) -> atune::Result<StudyId> {
            self.inner.create_study(cfg)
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

        fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> atune::Result<()> {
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

        fn get_state(&self, scope: &Scope) -> atune::Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn read_snapshot(&self, request: &SnapshotRequest) -> atune::Result<StorageSnapshot> {
            self.snapshot_reads.fetch_add(1, Ordering::SeqCst);
            self.inner.read_snapshot(request)
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> atune::Result<SyncPage> {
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
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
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
        pruned.intermediates.push(Intermediate {
            step: 10,
            values: vec![50.0],
        });
        view.upsert(pruned);
        view.upsert(trial(5, TrialState::Failed, None, 9e-3));
        StudySummary::new(&config, &view)
    }

    /// The growth panel: hidden for a closed study, shown with the newest
    /// lines and an honest total when a study grew (one line per bound
    /// movement in the live viewer).
    #[test]
    fn growth_panel_shows_newest_movements_and_total() {
        let closed = demo_summary();
        assert_eq!(
            super::super::render::growth_height(&closed),
            0,
            "closed study: no panel"
        );
        let area = Rect::new(0, 0, 80, 24);
        let mut buf = Buffer::empty(area);
        super::super::render::render_into(&mut buf, area, &closed, 1000);
        assert!(
            !buffer_text(&buf).contains("growth"),
            "closed study renders no growth panel"
        );

        let mut grown = demo_summary();
        grown.growth = (0..5)
            .map(|n| format!("after {n} trial(s): `lr` upper bound grew"))
            .collect();
        assert_eq!(
            super::super::render::growth_height(&grown),
            5,
            "four newest lines plus the title"
        );
        let mut buf = Buffer::empty(area);
        super::super::render::render_into(&mut buf, area, &grown, 1000);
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
        super::super::render::render_into(&mut buf, area, &summary, 1000);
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
        terminal
            .draw(|frame| super::super::render::draw(frame, &summary, 500))
            .unwrap();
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
        let mut reader =
            StudyReader::try_new(Arc::<CountingStorage>::clone(&storage), study).unwrap();
        assert_eq!(
            storage.snapshot_reads(),
            1,
            "reader construction performs the one intended initial hydration"
        );

        let mut poll_calls = 0;
        let mut read_calls = 0;
        let mut frames = Vec::new();
        // A long interval: the fake poll, not the clock, decides when the
        // refresh deadline "passes" (poll 3 reports a timeout).
        let interval = Duration::from_mins(1);
        super::run_loop_with_events(
            &mut reader,
            interval,
            |duration| {
                assert!(!duration.is_zero() && duration <= interval, "{duration:?}");
                poll_calls += 1;
                Ok(matches!(poll_calls, 1 | 2 | 4))
            },
            || {
                read_calls += 1;
                Ok(match read_calls {
                    1 => Event::Key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE)),
                    2 => Event::Resize(100, 26),
                    _ => Event::Key(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE)),
                })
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

        assert_eq!(frames, [(1, 0), (1, 0), (1, 0), (2, 1)]);
        assert_eq!(poll_calls, 4, "key, resize, timeout, and quit polls");
        assert_eq!(read_calls, 3, "read key, resize, and quit events");
        assert_eq!(
            storage.snapshot_reads(),
            2,
            "only the timeout refreshes; key, resize, and quit do not"
        );
    }

    #[test]
    fn steady_input_cannot_postpone_the_refresh_deadline() {
        let config = StudyConfig::new("steady")
            .with_directions([Direction::Minimize])
            .unwrap();
        let inner = Arc::new(MemStorage::new());
        let study = inner.create_study(config).unwrap();
        let storage = Arc::new(CountingStorage::new(Arc::clone(&inner)));
        let mut reader =
            StudyReader::try_new(Arc::<CountingStorage>::clone(&storage), study).unwrap();

        let reads_at_last_frame = Cell::new(0);
        let mut keys = 0_u32;
        super::run_loop_with_events(
            &mut reader,
            Duration::from_millis(20),
            |duration| {
                // Input arrives before every timeout: a held key.
                thread::sleep(duration.min(Duration::from_millis(2)));
                Ok(true)
            },
            || {
                keys += 1;
                // Quit once a refreshed frame was drawn, or give up so a
                // regression fails instead of hanging.
                let done = reads_at_last_frame.get() >= 2 || keys > 2_000;
                Ok(Event::Key(KeyEvent::new(
                    KeyCode::Char(if done { 'q' } else { 'x' }),
                    KeyModifiers::NONE,
                )))
            },
            |_| {
                reads_at_last_frame.set(storage.snapshot_reads());
                Ok(())
            },
        )
        .unwrap();

        assert!(
            storage.snapshot_reads() >= 2,
            "a held key must not starve the refresh ({keys} key events)"
        );
    }

    #[test]
    fn render_labels_best_effort_observation() {
        let mut summary = demo_summary();
        summary.consistency = SnapshotConsistency::BestEffort;
        let area = Rect::new(0, 0, 100, 26);
        let mut buf = Buffer::empty(area);
        super::super::render::render_into(&mut buf, area, &summary, 1000);
        assert!(buffer_text(&buf).contains("consistency: BestEffort"));
    }

    #[test]
    fn constrained_best_and_pending_state_reach_the_tui() {
        let mut summary = summary::constrained_fixture();
        assert_eq!(
            summary.best.as_ref().map(|trial| trial.number.get()),
            Some(1)
        );
        let key = OutboxKey::new(TrialId::new(1), WorkerId::new(7), 3);
        summary.pending_finalizations.push(OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![10.0]),
            phase: OutboxPhase::Effects,
            intent: FinalizationIntent::default(),
            completed_effects: vec![OutboxEffectKey::new(key, 11)],
        });

        let area = Rect::new(0, 0, 120, 40);
        let mut buf = Buffer::empty(area);
        super::super::render::render_into(&mut buf, area, &summary, 1000);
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
        let summary = StudySummary::new(&config, &view);
        let area = Rect::new(0, 0, 120, 40);
        let mut buf = Buffer::empty(area);
        super::super::render::render_into(&mut buf, area, &summary, 1000);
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
        fs::copy(&source, &copy).unwrap();
        let storage = Arc::new(JournalStorage::try_new_read_only(&copy).unwrap());
        let reader =
            StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, StudyId::new(0))
                .unwrap();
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
        super::super::render::render_into(&mut single_buffer, single_area, &single_summary, 1000);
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
        super::super::render::render_into(&mut multi_buffer, multi_area, &multi_summary, 1000);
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
            super::super::render::render_into(&mut buf, area, &summary, 1000);
        }
    }

    #[test]
    fn empty_study_renders_cleanly() {
        let config = StudyConfig::new("empty").with_seed(1);
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let summary = StudySummary::new(&config, &view);
        assert_eq!(summary.counts.total, 0);
        assert!(summary.best.is_none());
        assert_eq!(summary.history, [] as [(u64, f64); 0]);

        let area = Rect::new(0, 0, 80, 20);
        let mut buf = Buffer::empty(area);
        super::super::render::render_into(&mut buf, area, &summary, 1000);
        let text = buffer_text(&buf);
        assert!(text.contains("no completed trials yet"), "{text}");
        assert!(text.contains("no history yet"), "{text}");
    }

    /// A study whose only complete trial scored NaN has no best, and `top`
    /// says why instead of denying the completed trial its header counts.
    #[test]
    fn a_nan_only_study_explains_why_it_has_no_best() {
        let config = StudyConfig::new("nan").with_seed(1);
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let mut trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![f64::NAN]);
        view.upsert(trial);
        let summary = StudySummary::new(&config, &view);
        assert_eq!(summary.counts.complete, 1);
        assert!(summary.best.is_none());

        let area = Rect::new(0, 0, 80, 20);
        let mut buf = Buffer::empty(area);
        super::super::render::render_into(&mut buf, area, &summary, 1000);
        let text = buffer_text(&buf);
        assert!(
            text.contains("no best trial: no completed trial has a non-NaN objective value"),
            "{text}"
        );
        assert!(!text.contains("no completed trials yet"), "{text}");
    }

    #[test]
    fn spark_bars_rise_toward_the_optimum() {
        // Maximize: an improving curve → non-decreasing bars, best is tallest.
        let hist = vec![(0, 1.0), (1, 5.0), (2, 9.0)];
        let bars = super::super::render::spark_bars(&hist, Some(Direction::Maximize));
        let [bar_zero, bar_one, bar_two] = bars.as_slice() else {
            panic!("expected `bars` to have length 3, got {}", bars.len());
        };
        assert!(bar_zero <= bar_one && bar_one <= bar_two);
        assert_eq!(*bar_two, 100, "the incumbent best is a full bar");

        // Minimize: a decreasing best-so-far is still improvement → rising bars.
        let hist = vec![(0, 9.0), (1, 5.0), (2, 1.0)];
        let bars = super::super::render::spark_bars(&hist, Some(Direction::Minimize));
        let [bar_zero, bar_one, bar_two] = bars.as_slice() else {
            panic!("expected `bars` to have length 3, got {}", bars.len());
        };
        assert!(bar_zero <= bar_one && bar_one <= bar_two);
        assert_eq!(*bar_two, 100);

        // Degenerate cases: flat, empty, and directionless.
        assert_eq!(
            super::super::render::spark_bars(&[(0, 3.0), (1, 3.0)], Some(Direction::Minimize)),
            vec![50, 50]
        );
        assert_eq!(
            super::super::render::spark_bars(&[], Some(Direction::Maximize)),
            [] as [u64; 0]
        );
        assert_eq!(
            super::super::render::spark_bars(&hist, None),
            [] as [u64; 0]
        );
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
