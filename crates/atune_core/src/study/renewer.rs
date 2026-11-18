//! One background heartbeat for a durable claim, and the loss rule every
//! claim renewal follows.
//!
//! A study finalization claim ([`FinalizationLease`](super::finalization::FinalizationLease))
//! keeps itself fresh from a [`Renewer`] thread of its own while user code
//! runs. Trial leases ([`LeaseGuard`](super::runtime::LeaseGuard)) are renewed
//! together by their handle's one [`LeaseRenewals`](super::lease_renewals::LeaseRenewals)
//! worker. Both apply each attempt through [`GraceWindow::judge`], so
//! the loss rule cannot drift apart between them.
//!
//! # The loss rule
//!
//! A claim is marked lost only when
//!
//! - the backend proves another owner fenced it ([`Renewal::Lost`]);
//! - renewals kept failing for a whole grace window since the last successful
//!   renewal (since the claim started when none has succeeded yet), counted
//!   across a restart of a stopped trial lease; or
//! - the worker panics, in which case an unwind guard marks the claim lost
//!   without running `on_lost`.
//!
//! Any other failed attempt ([`Renewal::Failed`]) is retried on the normal
//! cadence. A transient storage error therefore never discards finished work
//! on its own: the fenced terminal compare-and-set remains the arbiter of who
//! owns the claim. Only the first case is [fenced](Verdict::Fenced): an
//! expired grace window (or a broken worker) proves nothing about the
//! backend, so a trial lease still attempts its fenced terminal commit after
//! one, and the backend's token comparison decides. Stopping is explicit and
//! joins the worker, so no renewal runs after [`Renewer::stop`] returns.
//!
//! # Bounded renewals
//!
//! Each `renew` call must return in bounded time. [`Renewer::stop`] waits for
//! an in-flight renewal, and the study stops a finalization renewer before
//! releasing the claim (and a trial lease before its fenced terminal commit),
//! so a renewal blocked on a stalled backend blocks that release or commit
//! too. Backends bound renewal I/O with their own timeouts; a timeout is an
//! ordinary [`Renewal::Failed`] attempt under the loss rule.

use core::fmt;
use core::fmt::Formatter;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use std::{io, thread};

/// What one renewal attempt established about the claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Renewal {
    /// The backend extended the claim; the grace window restarts.
    Renewed,
    /// The attempt failed without proving the claim gone. It is retried; only
    /// a failure streak that outlasts the grace window marks the claim lost.
    Failed,
    /// The backend proved the claim gone: another owner fenced it. Renewal
    /// stops and the claim is marked lost and [fenced](Verdict::Fenced).
    Lost,
}

/// What the [loss rule](self#the-loss-rule) makes of one attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// The claim is still held: renewed, or failed inside the grace window.
    Live,
    /// The backend proved the claim gone; it is lost and fenced.
    Fenced,
    /// Renewals failed for the whole grace window; the claim is lost.
    Expired,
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
/// trial lease and every replacement registration for the same lease.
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
    pub(crate) fn start() -> Self {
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

    /// The time since the window started.
    pub(crate) fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Applies the [loss rule](self#the-loss-rule) to one attempt's
    /// `outcome`, made `elapsed` after the window started: a success
    /// restarts the window, a proven loss fences the claim, and a failure
    /// expires it once the window since the last success reaches `grace`.
    /// `renewer` names the claim's renewal in the expiry warning.
    pub(crate) fn judge(
        &self,
        outcome: Renewal,
        elapsed: Duration,
        grace: Duration,
        renewer: &str,
    ) -> Verdict {
        match outcome {
            Renewal::Renewed => {
                self.record_renewal(elapsed);
                Verdict::Live
            }
            Renewal::Lost => Verdict::Fenced,
            Renewal::Failed if elapsed.saturating_sub(self.last_renewed()) >= grace => {
                tracing::warn!(
                    target: "atune_core::study",
                    renewer,
                    grace_ms = u64::try_from(grace.as_millis()).unwrap_or(u64::MAX),
                    event = "lease_renewal_grace_expired",
                    "renewals failed for the whole grace window; claim marked lost"
                );
                Verdict::Expired
            }
            Renewal::Failed => Verdict::Live,
        }
    }

    /// When the window started; a restarted trial lease keeps it.
    #[cfg(test)]
    pub(crate) fn started(&self) -> Instant {
        self.started
    }
}

/// A stop-and-join background renewal worker.
pub(crate) struct Renewer {
    lost: Arc<AtomicBool>,
    stop: Option<SyncSender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl fmt::Debug for Renewer {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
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
    ) -> io::Result<Self>
    where
        R: FnMut() -> Renewal + Send + 'static,
        L: FnOnce() + Send + 'static,
    {
        // Grace starts at the claim start: the claim was taken immediately
        // before its renewer is spawned.
        let window = GraceWindow::start();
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
    ) -> io::Result<Self>
    where
        R: FnMut() -> Renewal + Send + 'static,
        L: FnOnce() + Send + 'static,
        C: FnMut() -> Duration + Send + 'static,
    {
        let lost = Arc::new(AtomicBool::new(false));
        let thread_lost = Arc::clone(&lost);
        let (stop, wake) = mpsc::sync_channel(1);
        let worker = thread::Builder::new().name(name).spawn(move || {
            let mut loss_guard = WorkerLossGuard {
                lost: Arc::clone(&thread_lost),
                armed: true,
            };
            let lost = loop {
                match wake.recv_timeout(interval) {
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break false,
                    Err(RecvTimeoutError::Timeout) => {
                        let renewer = thread::current();
                        let renewer = renewer.name().unwrap_or("");
                        if window.judge(renew(), elapsed(), grace, renewer) != Verdict::Live {
                            break true;
                        }
                    }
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
            stop: Some(stop),
            worker: Some(worker),
        })
    }

    /// Whether the claim was marked lost.
    pub(crate) fn is_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    /// Whether the worker has not been [stopped](Self::stop) yet.
    pub(crate) const fn is_running(&self) -> bool {
        self.worker.is_some()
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
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::Duration;

    const TICK: Duration = Duration::from_millis(1);
    /// Effectively infinite for a test: a failure streak never outlasts it.
    const NEVER: Duration = Duration::from_hours(24);
    /// Diagnostic bound for a hung worker, never a pass condition.
    const DIAGNOSTIC: Duration = Duration::from_mins(1);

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
        assert_eq!(
            lost_calls.load(Ordering::SeqCst),
            0,
            "on_lost must not run while the worker unwinds"
        );
        renewer.stop();
    }

    #[test]
    fn a_join_failure_marks_loss() {
        let worker = thread::spawn(|| panic!("injected renewer join failure"));
        let mut renewer = Renewer::new_with_worker(worker);
        renewer.stop();
        assert!(renewer.is_lost());
    }

    /// The loss rule on exact offsets: a failure expires the window exactly
    /// when the time since the last success reaches the grace, a success
    /// moves that point, and a proven loss fences at once.
    #[test]
    fn judge_expires_a_failure_streak_exactly_at_the_grace() {
        use super::Verdict;
        let grace = Duration::from_secs(30);
        let window = GraceWindow::start();
        let nanosecond = Duration::from_nanos(1);
        let just_short = grace.checked_sub(nanosecond).unwrap();
        assert_eq!(
            window.judge(Renewal::Failed, just_short, grace, "t"),
            Verdict::Live
        );
        assert_eq!(
            window.judge(Renewal::Failed, grace, grace, "t"),
            Verdict::Expired
        );
        assert_eq!(
            window.judge(Renewal::Renewed, grace, grace, "t"),
            Verdict::Live
        );
        assert_eq!(window.last_renewed(), grace);
        assert_eq!(
            window.judge(
                Renewal::Failed,
                (grace * 2).checked_sub(nanosecond).unwrap(),
                grace,
                "t"
            ),
            Verdict::Live
        );
        assert_eq!(
            window.judge(Renewal::Failed, grace * 2, grace, "t"),
            Verdict::Expired
        );
        assert_eq!(
            window.judge(Renewal::Lost, Duration::ZERO, grace, "t"),
            Verdict::Fenced
        );
    }
}
