//! One background heartbeat for a durable claim.
//!
//! A trial lease ([`LeaseGuard`](super::runtime::LeaseGuard)) and a study
//! finalization claim ([`FinalizationLease`](super::finalization::FinalizationLease))
//! both keep a backend claim fresh from a worker thread while user code runs.
//! They share this one implementation so the loss rule and the stop-and-join
//! discipline cannot drift apart.
//!
//! # The loss rule
//!
//! A renewer marks its claim lost only when
//!
//! - the backend proves another owner fenced it ([`Renewal::Lost`]);
//! - renewals kept failing for a whole grace window since the last successful
//!   renewal (since the claim started when none has succeeded yet), counted
//!   across a [restart](Renewer::resume) of a stopped renewer; or
//! - the worker panics, in which case an unwind guard marks the claim lost
//!   without running `on_lost`.
//!
//! Any other failed attempt ([`Renewal::Failed`]) is retried on the normal
//! cadence. A transient storage error therefore never discards finished work
//! on its own: the fenced terminal compare-and-set remains the arbiter of who
//! owns the claim. Only the first case is [fenced](Renewer::is_fenced): an
//! expired grace window (or a broken worker) proves nothing about the
//! backend, so a trial lease still attempts its fenced terminal commit after
//! one, and the backend's token comparison decides. Stopping is explicit and joins the worker, so no renewal
//! runs after [`Renewer::stop`] returns.
//!
//! # Bounded renewals
//!
//! Each `renew` call must return in bounded time. [`Renewer::stop`] waits for
//! an in-flight renewal, and the study stops a trial's renewer before its
//! fenced terminal commit (and a finalization renewer before releasing the
//! claim), so a renewal blocked on a stalled backend blocks that commit or
//! release too. Backends bound renewal I/O with their own timeouts; a timeout
//! is an ordinary [`Renewal::Failed`] attempt under the loss rule.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// What one renewal attempt established about the claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Renewal {
    /// The backend extended the claim; the grace window restarts.
    Renewed,
    /// The attempt failed without proving the claim gone. It is retried; only
    /// a failure streak that outlasts the grace window marks the claim lost.
    Failed,
    /// The backend proved the claim gone: another owner fenced it. Renewal
    /// stops and the claim is marked lost and [fenced](Renewer::is_fenced).
    Lost,
}

struct WorkerLossGuard {
    lost: Arc<AtomicBool>,
    armed: bool,
}

impl Drop for WorkerLossGuard {
    fn drop(&mut self) {
        if self.armed {
            self.lost.store(true, Ordering::SeqCst);
        }
    }
}

/// When a claim's grace window started and when it last renewed, shared by a
/// renewer and every [replacement](Renewer::resume) for the same claim.
///
/// The last success is an offset from `started` in an atomic, so neither the
/// worker nor a later owner ever needs a lock to read or advance it.
#[derive(Clone, Debug)]
pub(crate) struct GraceWindow {
    started: Instant,
    /// Nanoseconds from `started` to the last successful renewal; zero until
    /// one succeeds, so the window then runs from the claim's start.
    last_renewed_nanos: Arc<AtomicU64>,
}

impl GraceWindow {
    /// A window starting now, for a freshly taken claim.
    fn start() -> Self {
        Self {
            started: Instant::now(),
            last_renewed_nanos: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Records a successful renewal `at` the given offset from the start.
    fn record_renewal(&self, at: Duration) {
        let nanos = u64::try_from(at.as_nanos()).unwrap_or(u64::MAX);
        self.last_renewed_nanos.fetch_max(nanos, Ordering::SeqCst);
    }

    /// The offset of the last successful renewal from the start.
    fn last_renewed(&self) -> Duration {
        Duration::from_nanos(self.last_renewed_nanos.load(Ordering::SeqCst))
    }

    /// When the window started; a resumed renewer keeps it.
    #[cfg(test)]
    pub(crate) fn started(&self) -> Instant {
        self.started
    }
}

/// A stop-and-join background renewal worker.
pub(crate) struct Renewer {
    lost: Arc<AtomicBool>,
    fenced: Arc<AtomicBool>,
    window: GraceWindow,
    stop: Option<SyncSender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl core::fmt::Debug for Renewer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Renewer")
            .field("lost", &self.is_lost())
            .field("running", &self.is_running())
            .finish_non_exhaustive()
    }
}

impl Renewer {
    /// Spawns a worker that calls `renew` every `interval` until stopped.
    ///
    /// `on_lost` runs once, on the worker thread, after the [loss rule](self#the-loss-rule)
    /// marks the claim lost. A panic marks the atomic loss flag during unwind;
    /// joining the worker observes that panic. The callback does not run when
    /// the renewer is stopped normally or unwinds.
    pub(crate) fn spawn<R, L>(
        name: String,
        interval: Duration,
        grace: Duration,
        renew: R,
        on_lost: L,
    ) -> std::io::Result<Self>
    where
        R: FnMut() -> Renewal + Send + 'static,
        L: FnOnce() + Send + 'static,
    {
        // Grace starts at the lease start: the claim was taken immediately
        // before its renewer is spawned.
        Self::resume(name, interval, grace, renew, on_lost, GraceWindow::start())
    }

    /// Spawns a replacement worker for a stopped renewer of the same claim,
    /// measuring its grace window from `window`, the
    /// [predecessor's](Self::grace_window) last successful renewal.
    ///
    /// A restart therefore does not reset the grace window: a claim whose
    /// renewals kept failing before the stop is marked lost by the first
    /// failed attempt after the window expired, exactly as if the worker had
    /// never stopped.
    pub(crate) fn resume<R, L>(
        name: String,
        interval: Duration,
        grace: Duration,
        renew: R,
        on_lost: L,
        window: GraceWindow,
    ) -> std::io::Result<Self>
    where
        R: FnMut() -> Renewal + Send + 'static,
        L: FnOnce() + Send + 'static,
    {
        let started = window.started;
        Self::spawn_timed(name, interval, grace, renew, on_lost, window, move || {
            started.elapsed()
        })
    }

    /// [`spawn`](Self::spawn) measuring the grace window with `elapsed`, the
    /// time since the claim started, so tests can drive it deterministically.
    fn spawn_timed<R, L, C>(
        name: String,
        interval: Duration,
        grace: Duration,
        mut renew: R,
        on_lost: L,
        window: GraceWindow,
        mut elapsed: C,
    ) -> std::io::Result<Self>
    where
        R: FnMut() -> Renewal + Send + 'static,
        L: FnOnce() + Send + 'static,
        C: FnMut() -> Duration + Send + 'static,
    {
        let lost = Arc::new(AtomicBool::new(false));
        let thread_lost = Arc::clone(&lost);
        let fenced = Arc::new(AtomicBool::new(false));
        let thread_fenced = Arc::clone(&fenced);
        let (stop, wake) = mpsc::sync_channel(1);
        let thread_window = window.clone();
        let worker = std::thread::Builder::new().name(name).spawn(move || {
            let mut loss_guard = WorkerLossGuard {
                lost: Arc::clone(&thread_lost),
                armed: true,
            };
            let lost = loop {
                match wake.recv_timeout(interval) {
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break false,
                    Err(RecvTimeoutError::Timeout) => match renew() {
                        Renewal::Renewed => thread_window.record_renewal(elapsed()),
                        Renewal::Lost => {
                            thread_fenced.store(true, Ordering::SeqCst);
                            break true;
                        }
                        Renewal::Failed => {
                            if elapsed().saturating_sub(thread_window.last_renewed()) >= grace {
                                tracing::warn!(
                                    target: "atune_core::study",
                                    renewer = std::thread::current().name().unwrap_or(""),
                                    grace_ms = u64::try_from(grace.as_millis())
                                        .unwrap_or(u64::MAX),
                                    event = "lease_renewal_grace_expired",
                                    "renewals failed for the whole grace window; claim marked lost"
                                );
                                break true;
                            }
                        }
                    },
                }
            };
            if lost {
                thread_lost.store(true, Ordering::SeqCst);
                loss_guard.armed = false;
                on_lost();
            } else {
                loss_guard.armed = false;
            }
        })?;
        Ok(Self {
            lost,
            fenced,
            window,
            stop: Some(stop),
            worker: Some(worker),
        })
    }

    /// The grace window this renewer measures from, for a
    /// [replacement](Self::resume) after a stop.
    pub(crate) fn grace_window(&self) -> GraceWindow {
        self.window.clone()
    }

    /// Whether the claim was marked lost.
    pub(crate) fn is_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    /// Whether the backend proved the claim fenced by another owner
    /// ([`Renewal::Lost`]), as opposed to a loss inferred from an expired
    /// grace window or a broken worker. A fenced claim implies
    /// [`is_lost`](Self::is_lost).
    pub(crate) fn is_fenced(&self) -> bool {
        self.fenced.load(Ordering::SeqCst)
    }

    /// Whether the worker has not been [stopped](Self::stop) yet.
    pub(crate) const fn is_running(&self) -> bool {
        self.worker.is_some()
    }

    /// Marks the claim lost without a worker, for an owner that cannot start
    /// the renewer meant to replace this stopped one.
    pub(crate) fn mark_lost(&self) {
        self.lost.store(true, Ordering::SeqCst);
    }

    /// Stops and joins the worker. Idempotent.
    ///
    /// After this returns no renewal is in flight or will start. It therefore
    /// waits for a renewal already in flight, which is why renewals must be
    /// [bounded](self#bounded-renewals). A worker that cannot be joined (it
    /// panicked outside its own guard) marks the claim lost.
    pub(crate) fn stop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.try_send(());
        }
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            self.lost.store(true, Ordering::SeqCst);
        }
    }

    /// Wraps an already running thread, for join-failure tests.
    #[cfg(test)]
    pub(crate) fn new_with_worker(worker: JoinHandle<()>) -> Self {
        let (stop, _wake) = mpsc::sync_channel(1);
        Self {
            lost: Arc::new(AtomicBool::new(false)),
            fenced: Arc::new(AtomicBool::new(false)),
            window: GraceWindow::start(),
            stop: Some(stop),
            worker: Some(worker),
        }
    }
}

impl Drop for Renewer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::{GraceWindow, Renewal, Renewer};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    const TICK: Duration = Duration::from_millis(1);
    /// Effectively infinite for a test: a failure streak never outlasts it.
    const NEVER: Duration = Duration::from_hours(24);
    /// Diagnostic bound for a hung worker, never a pass condition.
    const DIAGNOSTIC: Duration = Duration::from_secs(60);

    /// Replays scripted outcomes, then `Renewed`, and reports each call.
    fn scripted(
        script: Vec<Renewal>,
    ) -> (
        impl FnMut() -> Renewal + Send + 'static,
        mpsc::Receiver<usize>,
    ) {
        let (calls, seen) = mpsc::channel();
        let mut script = script.into_iter();
        let mut count = 0;
        let renew = move || {
            count += 1;
            let _ = calls.send(count);
            script.next().unwrap_or(Renewal::Renewed)
        };
        (renew, seen)
    }

    fn wait_for_call(seen: &mpsc::Receiver<usize>, call: usize) {
        loop {
            let got = seen
                .recv_timeout(DIAGNOSTIC)
                .expect("diagnostic timeout: renewer stopped calling renew");
            if got >= call {
                return;
            }
        }
    }

    #[test]
    fn transient_failures_inside_the_grace_window_are_retried() {
        let lost_calls = Arc::new(AtomicUsize::new(0));
        let on_lost = Arc::clone(&lost_calls);
        let (renew, seen) = scripted(vec![Renewal::Failed, Renewal::Failed, Renewal::Failed]);
        let mut renewer = Renewer::spawn("test-retry".into(), TICK, NEVER, renew, move || {
            on_lost.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();
        // The fifth call proves the worker kept renewing past three failures.
        wait_for_call(&seen, 5);
        assert!(!renewer.is_lost(), "a transient failure must not mark loss");
        renewer.stop();
        assert!(!renewer.is_lost());
        assert_eq!(lost_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_failure_streak_past_the_grace_window_marks_loss() {
        let lost_calls = Arc::new(AtomicUsize::new(0));
        let on_lost = Arc::clone(&lost_calls);
        let (lost_tx, lost_rx) = mpsc::channel();
        let mut renewer = Renewer::spawn(
            "test-grace".into(),
            TICK,
            Duration::ZERO,
            || Renewal::Failed,
            move || {
                on_lost.fetch_add(1, Ordering::SeqCst);
                let _ = lost_tx.send(());
            },
        )
        .unwrap();
        lost_rx
            .recv_timeout(DIAGNOSTIC)
            .expect("diagnostic timeout: grace expiry did not mark loss");
        assert!(renewer.is_lost());
        renewer.stop();
        assert!(renewer.is_lost());
        assert_eq!(lost_calls.load(Ordering::SeqCst), 1, "on_lost runs once");
    }

    /// A success inside a failure streak restarts the grace window: with a
    /// scripted clock advancing 4 ms per attempt and a 10 ms grace, loss
    /// comes 12 ms after the success (the sixth attempt), not 12 ms after the
    /// start (which the fourth attempt would already exceed).
    #[test]
    fn a_successful_renewal_restarts_the_grace_window() {
        const STEP_MS: u64 = 4;
        let clock = Arc::new(AtomicU64::new(0));
        let (mut scripted_renew, seen) = scripted(vec![
            Renewal::Failed,
            Renewal::Failed,
            Renewal::Renewed,
            Renewal::Failed,
            Renewal::Failed,
            Renewal::Failed,
        ]);
        let ticking = Arc::clone(&clock);
        let renew = move || {
            ticking.fetch_add(STEP_MS, Ordering::SeqCst);
            scripted_renew()
        };
        let now = Arc::clone(&clock);
        let (lost_tx, lost_rx) = mpsc::channel();
        let mut renewer = Renewer::spawn_timed(
            "test-grace-restart".into(),
            TICK,
            Duration::from_millis(10),
            renew,
            move || {
                let _ = lost_tx.send(());
            },
            GraceWindow::start(),
            move || Duration::from_millis(now.load(Ordering::SeqCst)),
        )
        .unwrap();
        lost_rx
            .recv_timeout(DIAGNOSTIC)
            .expect("diagnostic timeout: the second failure streak did not mark loss");
        assert!(renewer.is_lost());
        renewer.stop();
        let calls: Vec<usize> = seen.try_iter().collect();
        assert_eq!(
            calls,
            (1..=6).collect::<Vec<_>>(),
            "loss on the third failure after the success, and no renewal after it"
        );
        assert_eq!(clock.load(Ordering::SeqCst), 6 * STEP_MS);
    }

    /// a replacement worker keeps its predecessor's last successful
    /// renewal, so a restart cannot reset an expired grace window. The
    /// replacement's very first failed attempt marks loss because the window
    /// expired while no worker ran; a fresh window would have retried it.
    #[test]
    fn a_resumed_renewer_keeps_the_predecessors_grace_window() {
        let grace = Duration::from_millis(50);
        let (renew, seen) = scripted(vec![Renewal::Renewed]);
        let mut first =
            Renewer::spawn("test-resume-first".into(), TICK, NEVER, renew, || {}).unwrap();
        seen.recv_timeout(DIAGNOSTIC)
            .expect("diagnostic timeout: the first renewal never ran");
        first.stop();
        let window = first.grace_window();
        let renewed = window.last_renewed();
        assert!(renewed > Duration::ZERO, "the success is recorded");
        // The pause between stop and restart outlasts the grace window.
        std::thread::sleep(grace * 2);

        let (failing, attempts) = scripted(vec![Renewal::Failed; 8]);
        let (lost_tx, lost_rx) = mpsc::channel();
        let mut second = Renewer::resume(
            "test-resume-second".into(),
            TICK,
            grace,
            failing,
            move || {
                let _ = lost_tx.send(());
            },
            window,
        )
        .unwrap();
        lost_rx
            .recv_timeout(DIAGNOSTIC)
            .expect("diagnostic timeout: the resumed renewer never marked loss");
        second.stop();
        assert!(second.is_lost() && !second.is_fenced());
        assert_eq!(
            attempts.try_iter().collect::<Vec<_>>(),
            [1],
            "the first failed attempt after the restart marks loss"
        );
        assert_eq!(second.grace_window().last_renewed(), renewed);
    }

    #[test]
    fn a_fenced_renewal_marks_loss_and_stops_renewing() {
        let (lost_tx, lost_rx) = mpsc::channel();
        let (renew, seen) = scripted(vec![Renewal::Renewed, Renewal::Lost]);
        let mut renewer = Renewer::spawn("test-lost".into(), TICK, NEVER, renew, move || {
            let _ = lost_tx.send(());
        })
        .unwrap();
        lost_rx
            .recv_timeout(DIAGNOSTIC)
            .expect("diagnostic timeout: fenced renewal did not mark loss");
        assert!(renewer.is_lost());
        renewer.stop();
        let calls: Vec<usize> = seen.try_iter().collect();
        assert_eq!(calls, vec![1, 2], "no renewal after the fenced one");
    }

    #[test]
    fn stop_joins_without_loss_and_no_renewal_follows() {
        let lost_calls = Arc::new(AtomicUsize::new(0));
        let on_lost = Arc::clone(&lost_calls);
        let (renew, seen) = scripted(Vec::new());
        let mut renewer = Renewer::spawn("test-stop".into(), TICK, NEVER, renew, move || {
            on_lost.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();
        wait_for_call(&seen, 1);
        renewer.stop();
        let _ = seen.try_iter().count();
        // The renewal closure (and its sender) died with the joined worker:
        // no renewal can follow `stop`.
        assert_eq!(
            seen.recv_timeout(DIAGNOSTIC),
            Err(mpsc::RecvTimeoutError::Disconnected),
            "the renewal worker outlived stop"
        );
        assert!(!renewer.is_lost());
        renewer.stop();
        assert!(!renewer.is_lost(), "a repeated stop is a no-op");
        assert_eq!(lost_calls.load(Ordering::SeqCst), 0, "a stop is not a loss");
    }

    #[test]
    fn a_panicking_renewal_marks_loss_without_running_callback() {
        let lost_calls = Arc::new(AtomicUsize::new(0));
        let on_lost_calls = Arc::clone(&lost_calls);
        let (panic_tx, panic_rx) = mpsc::channel();
        let mut renewer = Renewer::spawn(
            "test-panic".into(),
            TICK,
            NEVER,
            move || -> Renewal {
                let _ = panic_tx.send(());
                panic!("injected renewal panic")
            },
            move || {
                on_lost_calls.fetch_add(1, Ordering::SeqCst);
            },
        )
        .unwrap();
        panic_rx
            .recv_timeout(DIAGNOSTIC)
            .expect("diagnostic timeout: renewal worker did not start");
        let worker = renewer.worker.take().expect("worker is running");
        assert!(
            worker.join().is_err(),
            "renewal panic must escape the worker"
        );
        assert!(!renewer.is_running(), "joined worker is no longer tracked");
        assert!(renewer.is_lost());
        assert!(
            !renewer.is_fenced(),
            "a worker panic does not prove fencing"
        );
        assert_eq!(
            lost_calls.load(Ordering::SeqCst),
            0,
            "on_lost must not run while the worker unwinds"
        );
        renewer.stop();
    }

    #[test]
    fn a_join_failure_marks_loss() {
        let worker = std::thread::spawn(|| panic!("injected renewer join failure"));
        let mut renewer = Renewer::new_with_worker(worker);
        renewer.stop();
        assert!(renewer.is_lost());
    }
}
