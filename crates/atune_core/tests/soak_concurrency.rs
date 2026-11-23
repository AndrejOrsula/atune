//! The concurrency soak: one on-disk journal study runs 64
//! concurrent trials for a day, and no part of the loop may stall.
//!
//! Ignored by default. The duration comes from `ATUNE_SOAK_SECS` (default
//! 86 400, one day); the acceptance run archives the test's stderr:
//!
//! ```text
//! ATUNE_SOAK_SECS=86400 cargo +1.92.0 test --locked -p atune_core --features system \
//!   --test soak_concurrency -- --ignored --nocapture --exact \
//!   a_day_of_64_concurrent_trials_never_stalls 2>&1 | tee soak.log
//! ```
//!
//! The trials share the study the supported way: one handle with
//! `parallelism(64)` drives `optimize`, and a wall-clock `Budget` deadline
//! stops new asks, so the run ends when the in-flight trials finish. A monitor
//! thread watches the same storage through its public observation feed only
//! (`Storage::sync` deltas, polled every 250 ms; a lease renewal commits a
//! delta carrying the trial's `heartbeat_millis`) and measures two stalls:
//!
//! - the completion gap, the longest stretch in which no trial reached a
//!   terminal state anywhere in the study; and
//! - the heartbeat age, the longest a `Running` trial's lease heartbeat went
//!   unrenewed, sampled once a second for every running trial against the
//!   system clock the study runs on.
//!
//! The journal lives under the system temp directory (`TMPDIR`), so point
//! that at the disk under test. A progress line goes to stderr every minute,
//! a `soak: stall` line at the onset of the first completion gap above 30 s
//! (so a log dates a stall that never ends), and a summary line at the end.
//!
//! Either above 30 s, or any worker or monitor error, fails the soak.
#![cfg(feature = "system")]

mod support;

use atune_core::clock::{Clock, SystemClock};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::space::Scale;
use atune_core::storage::{Cursor, JournalStorage, Storage, SyncPage};
use atune_core::study::{Budget, Study, StudyConfig};
use atune_core::trial::{TrialDelta, TrialState};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use std::{env, fs, io, thread};
use support::TempDir;

/// Concurrent trials, as the `parallelism` the handle runs with.
const CONCURRENCY: usize = 64;
/// [`CONCURRENCY`] for the throughput bounds.
const CONCURRENCY_U64: u64 = 64;
/// The longest tolerated completion gap or heartbeat age.
const STALL_LIMIT: Duration = Duration::from_secs(30);
/// Soak duration when `ATUNE_SOAK_SECS` is unset: one day.
const DEFAULT_SOAK_SECS: u64 = 86_400;
/// How often the monitor syncs the study's deltas.
const POLL_EVERY: Duration = Duration::from_millis(250);
/// How often the monitor samples every running trial's heartbeat.
const HEARTBEAT_EVERY: Duration = Duration::from_secs(1);
/// How often the monitor prints a progress line.
const PROGRESS_EVERY: Duration = Duration::from_mins(1);
/// Intermediate reports per trial; the objective's sleep is split evenly.
const STEPS: u32 = 3;
/// The objective's shortest and longest sleep, in seconds. The 100 s mean
/// paces a day at about 55k trials, the scale of a long real study, so a
/// default-limit journal must snapshot and compact through it.
const MIN_SLEEP_SECS: f64 = 2.0;
const MAX_SLEEP_SECS: f64 = 198.0;
/// Share of trials the objective prunes after its second report, and share
/// it fails after its last, so both finalization paths stay exercised.
const PRUNE_SHARE: f64 = 0.05;
const FAIL_SHARE: f64 = 0.05;

/// What the monitor saw.
#[derive(Debug, Default)]
struct Watch {
    complete: u64,
    pruned: u64,
    failed: u64,
    running: usize,
    max_completion_gap: Duration,
    max_heartbeat_age: Duration,
    heartbeat_samples: u64,
    errors: u64,
    first_error: Option<String>,
}

impl Watch {
    fn finished(&self) -> u64 {
        self.complete + self.pruned + self.failed
    }

    fn record_error(&mut self, error: &Error) {
        self.errors += 1;
        self.first_error.get_or_insert_with(|| error.to_string());
    }

    fn line(&self, label: &str, started: Instant, journal_bytes: u64) -> String {
        format!(
            "soak: {label} t={}s completed={} pruned={} failed={} running={} \
             max_completion_gap={:.1}s max_heartbeat_age={:.1}s heartbeat_samples={} \
             errors={} journal_bytes={journal_bytes}",
            started.elapsed().as_secs(),
            self.complete,
            self.pruned,
            self.failed,
            self.running,
            self.max_completion_gap.as_secs_f64(),
            self.max_heartbeat_age.as_secs_f64(),
            self.heartbeat_samples,
            self.errors,
        )
    }
}

/// The soak's objective: a seeded-random sleep split over [`STEPS`] reports,
/// then complete, prune or fail by a seeded draw. Both draws are suggestions,
/// so the study seed fixes every trial's duration and fate.
fn objective(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let seconds = ctx.suggest_f64("sleep_s", MIN_SLEEP_SECS..=MAX_SLEEP_SECS, Scale::Linear)?;
    let fate = ctx.suggest_f64("fate", 0.0..=1.0, Scale::Linear)?;
    let slice = Duration::from_secs_f64(seconds) / STEPS;
    let mut loss = seconds;
    for step in 1..=STEPS {
        thread::sleep(slice);
        loss *= 0.5 + fate / 2.0;
        ctx.report(u64::from(step), &[loss])?;
        if step == 2 && fate < PRUNE_SHARE {
            return Err(Error::TrialPruned);
        }
    }
    if fate > 1.0 - FAIL_SHARE {
        return Err(Error::objective(io::Error::other(
            "soak: injected objective failure",
        )));
    }
    Ok(loss.into())
}

/// Bytes under the study directory: the canonical journal, its data files
/// and sidecars.
fn dir_bytes(path: &Path) -> io::Result<u64> {
    let mut total = 0;
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        total += if meta.is_dir() {
            dir_bytes(&entry.path())?
        } else {
            meta.len()
        };
    }
    Ok(total)
}

/// This process's live threads, where the OS exposes them.
fn live_threads() -> Option<usize> {
    fs::read_dir("/proc/self/task").ok().map(Iterator::count)
}

/// The monitor's incremental view of the study, folded from
/// [`Storage::sync`]'s latest-state deltas.
#[derive(Debug)]
struct Feed {
    cursor: Cursor,
    /// Live trials and the lease heartbeat their latest delta carries.
    running: BTreeMap<TrialId, Option<u64>>,
    /// Indexed by trial number: counts each terminal trial once even when a
    /// later delta repeats its terminal state.
    seen: Vec<bool>,
}

impl Feed {
    const fn new() -> Self {
        Self {
            cursor: Cursor::BEGIN,
            running: BTreeMap::new(),
            seen: Vec::new(),
        }
    }

    /// Folds one sync into `watch`; returns whether any trial finished.
    fn fold(&mut self, storage: &dyn Storage, study: StudyId, watch: &mut Watch) -> Result<bool> {
        let SyncPage {
            deltas,
            cursor: next,
            ..
        } = storage.sync(study, self.cursor)?;
        self.cursor = next;
        let mut finished = false;
        for delta in deltas {
            finished |= self.fold_delta(delta, watch)?;
        }
        watch.running = self.running.len();
        Ok(finished)
    }

    fn fold_delta(&mut self, delta: TrialDelta, watch: &mut Watch) -> Result<bool> {
        let trial = delta.trial;
        let number = usize::try_from(trial.number.get())
            .map_err(|_| Error::Storage("trial number exceeds usize".into()))?;
        if self.seen.len() <= number {
            self.seen.resize(number + 1, false);
        }
        if trial.state == TrialState::Running {
            self.running.insert(trial.id, trial.heartbeat_millis);
            return Ok(false);
        }
        self.running.remove(&trial.id);
        let counter = match trial.state {
            TrialState::Complete => &mut watch.complete,
            TrialState::Pruned => &mut watch.pruned,
            TrialState::Failed => &mut watch.failed,
            _ => return Ok(false),
        };
        if !self.seen[number] {
            self.seen[number] = true;
            *counter += 1;
            return Ok(true);
        }
        Ok(false)
    }

    /// Ages every running trial's last synced heartbeat against `now_millis`.
    /// A lease renewal commits a trial delta carrying its timestamp, so a sync
    /// lag can only overstate the age, never hide a stall.
    fn sample_heartbeats(&self, now_millis: u64, watch: &mut Watch) {
        for at in self.running.values().flatten() {
            let age = Duration::from_millis(now_millis.saturating_sub(*at));
            watch.max_heartbeat_age = watch.max_heartbeat_age.max(age);
            watch.heartbeat_samples += 1;
        }
    }
}

/// The monitor loop: runs until `done` is set, then folds one last sync so
/// the counts cover every trial the workers finished.
fn monitor(
    storage: &dyn Storage,
    study: StudyId,
    done: &AtomicBool,
    started: Instant,
    dir: &Path,
) -> Watch {
    let clock = SystemClock::new();
    let mut watch = Watch::default();
    let mut feed = Feed::new();
    let mut last_finish = started;
    let mut next_heartbeat = started;
    let mut next_progress = started + PROGRESS_EVERY;
    loop {
        let stopping = done.load(Ordering::SeqCst);
        match feed.fold(storage, study, &mut watch) {
            Ok(true) => last_finish = Instant::now(),
            Ok(false) => {}
            Err(error) => watch.record_error(&error),
        }
        let now = Instant::now();
        record_completion_gap(&mut watch, now - last_finish, started, dir);
        if stopping {
            return watch;
        }
        if now >= next_heartbeat {
            next_heartbeat = now + HEARTBEAT_EVERY;
            feed.sample_heartbeats(clock.now_millis(), &mut watch);
        }
        if now >= next_progress {
            next_progress += PROGRESS_EVERY;
            eprintln!(
                "{}",
                watch.line("progress", started, dir_bytes(dir).unwrap_or(0))
            );
        }
        thread::sleep(POLL_EVERY);
    }
}

fn record_completion_gap(watch: &mut Watch, gap: Duration, started: Instant, dir: &Path) {
    // Log a stall's onset once, so an archived log dates it even when
    // the stall never ends and the run has to be killed.
    let onset = gap > STALL_LIMIT && watch.max_completion_gap <= STALL_LIMIT;
    watch.max_completion_gap = watch.max_completion_gap.max(gap);
    if onset {
        eprintln!(
            "{}",
            watch.line("stall", started, dir_bytes(dir).unwrap_or(0))
        );
    }
}

/// Reopens the journal read-only and folds its whole study from the
/// beginning, as the monitor folded it live.
fn replayed(path: &Path, study: StudyId) -> Result<Watch> {
    let reopened = JournalStorage::try_new_read_only(path)?;
    let mut watch = Watch::default();
    Feed::new().fold(&reopened, study, &mut watch)?;
    Ok(watch)
}

#[test]
#[ignore = "soak: runs ATUNE_SOAK_SECS (default 86400 s) of 64 concurrent trials"]
fn a_day_of_64_concurrent_trials_never_stalls() {
    let secs = env::var("ATUNE_SOAK_SECS").map_or(DEFAULT_SOAK_SECS, |raw| {
        raw.parse()
            .expect("ATUNE_SOAK_SECS is a whole number of seconds")
    });
    assert!(secs > 0, "ATUNE_SOAK_SECS must be positive");
    let threads_before = live_threads();
    let dir = TempDir::new("soak");
    let path = dir.join("study.jsonl");
    let storage: Arc<dyn Storage> = Arc::new(JournalStorage::try_new(&path).expect("open journal"));
    let clock = Arc::new(SystemClock::new());
    // Taken before the deadline, so `elapsed` is never short of `secs`.
    let started = Instant::now();
    let deadline = clock.now_millis() + secs * 1_000;
    let study = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(clock)
        .budget(Budget::new().with_deadline_millis(deadline))
        .parallelism(CONCURRENCY)
        .create(StudyConfig::new("soak-concurrency").with_seed(2_026))
        .expect("create the soak study");
    let study_id = study.id();
    eprintln!(
        "soak: start secs={secs} concurrency={CONCURRENCY} journal={}",
        path.display()
    );

    let done = AtomicBool::new(false);
    let (outcome, watch) = thread::scope(|scope| {
        let watcher = scope.spawn(|| monitor(&*storage, study_id, &done, started, dir.path()));
        let outcome = study.optimize(objective);
        done.store(true, Ordering::SeqCst);
        (outcome, watcher.join().expect("the monitor thread"))
    });
    let elapsed = started.elapsed();
    let worker_errors = u64::from(outcome.is_err());
    eprintln!(
        "{} elapsed={:.1}s worker_errors={worker_errors}",
        watch.line("summary", started, dir_bytes(dir.path()).unwrap_or(0)),
        elapsed.as_secs_f64()
    );

    outcome.expect("no optimize worker error");
    assert_eq!(
        watch.errors, 0,
        "monitor errors, first: {:?}",
        watch.first_error
    );
    assert!(
        watch.max_completion_gap <= STALL_LIMIT,
        "no trial finished for {:?}",
        watch.max_completion_gap
    );
    assert!(
        watch.heartbeat_samples > 0,
        "the monitor sampled no heartbeat"
    );
    assert!(
        watch.max_heartbeat_age <= STALL_LIMIT,
        "a running trial's heartbeat went unrenewed for {:?}",
        watch.max_heartbeat_age
    );
    assert_eq!(watch.running, 0, "trials left running after the deadline");
    // Every slot finishes a trial at least every MAX_SLEEP_SECS when nothing
    // stalls; half that rate is the floor, the MIN_SLEEP_SECS rate (plus the
    // first wave) the ceiling.
    let finished = watch.finished();
    assert!(watch.complete > 0, "no trial completed");
    assert!(
        finished >= CONCURRENCY_U64 * secs / 396,
        "{finished} trials in {secs} s"
    );
    assert!(
        finished <= CONCURRENCY_U64 * (secs / 2 + 1),
        "{finished} trials in {secs} s"
    );
    assert!(
        elapsed >= Duration::from_secs(secs),
        "stopped early: {elapsed:?}"
    );
    // The deadline stops new asks; a trial asked just before it still sleeps
    // up to MAX_SLEEP_SECS, and finishing it may stall no longer than the
    // configured completion-gap bound.
    assert!(
        elapsed
            <= Duration::from_secs(secs) + Duration::from_secs_f64(MAX_SLEEP_SECS) + STALL_LIMIT,
        "overran the deadline: {elapsed:?}"
    );

    drop(study);
    drop(storage);
    let durable = replayed(&path, study_id).expect("reopen and replay read-only");
    assert_eq!(
        (
            durable.complete,
            durable.pruned,
            durable.failed,
            durable.running
        ),
        (watch.complete, watch.pruned, watch.failed, 0),
        "the reopened journal holds what the monitor counted"
    );
    drop(dir);
    if let (Some(before), Some(after)) = (threads_before, live_threads()) {
        assert!(
            after <= before,
            "threads leaked: {before} before, {after} after"
        );
    }
}
