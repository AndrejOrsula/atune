//! One renewal worker for every live trial lease of a study handle.
//!
//! Each live trial used to renew its lease from a [`Renewer`](super::renewer::Renewer)
//! thread of its own, one durable write per trial and tick: 64 live trials
//! asked a journal for 64 synced appends a second, more than it sustains.
//! A handle now keeps one [`LeaseRenewals`] worker that renews every
//! registered lease with one
//! [`renew_batch`](crate::storage::TrialLifecycleStorage::renew_batch) call
//! per tick and applies each answer to its own lease under the
//! [loss rule](super::renewer#the-loss-rule), so one trial's refusal never
//! touches another's lease.
//!
//! With healthy bookkeeping, [`LeaseRenewal::stop`] waits for settlement of
//! a batch in flight, applies its answer, and prevents subsequent renewal of
//! that lease. A replacement registration continues the stopped one's grace
//! window. A worker panic marks every registered lease lost without
//! running its `on_lost`; the worker exits once no lease is registered, and
//! the next registration starts a fresh one.
//!
//! Poison makes bookkeeping terminal and stopping best-effort: the lease is
//! treated as lost, but an already-started renewal or settlement, including
//! an unpoisoned `on_lost` callback, can outlive the call. Dropping the hub may
//! detach rather than join the worker. Backend token fencing remains necessary.

use super::renewer::{GraceWindow, Renewal, Verdict};
use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::storage::{LeaseObservation, RenewRequest, TrialOwnerToken};
use crate::telemetry::OperationId;
use core::fmt::{Debug, Formatter};
use core::{fmt, result};
#[cfg(test)]
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LockResult, Mutex, MutexGuard, WaitTimeoutResult};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use std::{io, thread};

/// How often a stop waiting on a batch in flight rechecks poison, which
/// notifies no condvar.
const POISON_POLL: Duration = Duration::from_millis(100);

/// The batched backend renewal a handle's worker calls once per tick.
pub(crate) type BatchRenew =
    Arc<dyn Fn(&[RenewRequest]) -> Result<Vec<Result<LeaseObservation>>> + Send + Sync>;

/// Turns one lease's answer, from a batch that took `latency`, into an
/// attempt outcome, recording its telemetry.
pub(crate) type Classify =
    fn(TrialOwnerToken, OperationId, Duration, result::Result<(), &Error>) -> Renewal;

#[cfg(test)]
std::thread_local! {
    /// Fails this thread's next worker start, as an exhausted thread limit
    /// would.
    static FAIL_NEXT_SPAWN: Cell<bool> = const { Cell::new(false) };
}

/// Makes this thread's next worker start fail.
#[cfg(test)]
pub(crate) fn fail_next_spawn() {
    FAIL_NEXT_SPAWN.set(true);
}

/// Locks `mutex` only while it is healthy.
fn lock<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    mutex.lock().ok()
}

/// The registration error for terminal renewal bookkeeping.
fn poisoned_renewals() -> io::Error {
    io::Error::other("trial lease renewal bookkeeping is poisoned")
}

/// A handle's one renewal worker and the leases it renews.
pub(crate) struct LeaseRenewals {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Debug for LeaseRenewals {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("LeaseRenewals");
        match lock(&self.shared.leases) {
            Some(leases) => {
                debug
                    .field("leases", &leases.live.len())
                    .field("worker_running", &leases.worker_running);
            }
            None => {
                debug.field("leases", &"poisoned");
            }
        }
        if self.worker.is_poisoned() {
            debug.field("worker", &"poisoned");
        }
        if self.shared.broken.load(Ordering::SeqCst) {
            debug.field("broken", &true);
        }
        debug.finish_non_exhaustive()
    }
}

/// What the worker and every registration share.
struct Shared {
    renew: BatchRenew,
    classify: Classify,
    clock: Arc<dyn Clock>,
    interval: Duration,
    grace: Duration,
    leases: Mutex<Leases>,
    /// Signalled when a batch settles, a lease leaves, or the hub shuts down.
    changed: Condvar,
    /// Terminal bookkeeping failure, observable without reading `leases`.
    broken: AtomicBool,
}

/// The registered leases and the worker's state, under one lock.
#[derive(Default)]
struct Leases {
    live: BTreeMap<u64, Arc<Lease>>,
    next_key: u64,
    /// A batch is between its snapshot of `live` and its settlement.
    in_flight: bool,
    /// A worker thread is running (or about to); cleared by the worker itself.
    worker_running: bool,
    shutdown: bool,
}

/// One registered lease, shared by its registration and the worker.
struct Lease {
    /// Names the lease in its expiry warning, as its own renewer thread did.
    name: String,
    token: TrialOwnerToken,
    operation: OperationId,
    window: GraceWindow,
    lost: AtomicBool,
    fenced: AtomicBool,
    on_lost: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Lease {
    /// Applies one attempt's outcome under the loss rule; a lost lease runs
    /// its `on_lost` once if the callback mutex is healthy.
    fn settle(&self, outcome: Renewal, grace: Duration) {
        let verdict = self
            .window
            .judge(outcome, self.window.elapsed(), grace, &self.name);
        if verdict == Verdict::Live {
            return;
        }
        self.fenced
            .fetch_or(verdict == Verdict::Fenced, Ordering::SeqCst);
        self.lost.store(true, Ordering::SeqCst);
        let on_lost = lock(&self.on_lost).and_then(|mut on_lost| on_lost.take());
        if let Some(on_lost) = on_lost {
            on_lost();
        }
    }
}

/// Marks every registered lease lost if the worker unwinds, without running
/// any `on_lost`, and releases a [`LeaseRenewal::stop`] waiting on the batch.
/// Poison instead publishes terminal loss without accessing the registry.
struct WorkerGuard<'shared> {
    shared: &'shared Shared,
    armed: bool,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let Some(mut leases) = self.shared.leases() else {
            return;
        };
        for lease in leases.live.values() {
            lease.lost.store(true, Ordering::SeqCst);
        }
        leases.live.clear();
        leases.in_flight = false;
        leases.worker_running = false;
        self.shared.changed.notify_all();
    }
}

impl Shared {
    /// Whether bookkeeping is terminal, without accessing protected data.
    fn is_broken(&self) -> bool {
        self.broken.load(Ordering::SeqCst) || self.leases.is_poisoned()
    }

    /// Publishes terminal failure without needing the bookkeeping mutex.
    fn break_worker(&self) {
        self.broken.store(true, Ordering::SeqCst);
        self.changed.notify_all();
    }

    /// The lease bookkeeping while it is healthy; `None` once it is terminal,
    /// with that failure published to every waiter.
    fn leases(&self) -> Option<MutexGuard<'_, Leases>> {
        let leases = if self.broken.load(Ordering::SeqCst) {
            None
        } else {
            lock(&self.leases)
        };
        if leases.is_none() {
            self.break_worker();
        }
        leases
    }

    /// `leases` back from a wait on `changed`, while bookkeeping is healthy.
    fn rewait<'shared>(
        &self,
        waited: LockResult<(MutexGuard<'shared, Leases>, WaitTimeoutResult)>,
    ) -> Option<MutexGuard<'shared, Leases>> {
        match waited {
            Ok((leases, _)) if !self.broken.load(Ordering::SeqCst) => Some(leases),
            _ => {
                self.break_worker();
                None
            }
        }
    }

    /// The worker: one batch per tick until no lease is left or bookkeeping fails.
    fn run(&self) {
        let mut guard = WorkerGuard {
            shared: self,
            armed: true,
        };
        while let Some(batch) = self.next_batch() {
            self.renew_all(&batch);
            let Some(mut leases) = self.leases() else {
                return;
            };
            leases
                .live
                .retain(|_, lease| !lease.lost.load(Ordering::SeqCst));
            leases.in_flight = false;
            self.changed.notify_all();
        }
        guard.armed = false;
    }

    /// Waits one interval, then snapshots the live leases as the next batch.
    /// Returns `None` on shutdown, an empty registry, or terminal bookkeeping.
    fn next_batch(&self) -> Option<Vec<Arc<Lease>>> {
        let deadline = Instant::now() + self.interval;
        let mut leases = self.leases()?;
        loop {
            if leases.shutdown || leases.live.is_empty() {
                leases.worker_running = false;
                return None;
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            leases = self.rewait(self.changed.wait_timeout(leases, left))?;
        }
        leases.in_flight = true;
        Some(leases.live.values().cloned().collect())
    }

    /// Renews `batch` with one backend call and settles each lease with its
    /// own answer; a whole-call error or a missing answer is each lease's.
    fn renew_all(&self, batch: &[Arc<Lease>]) {
        let requests: Vec<RenewRequest> = batch
            .iter()
            .map(|lease| {
                RenewRequest::new(lease.token, self.clock.now_millis())
                    .with_operation(lease.operation)
            })
            .collect();
        let started = Instant::now();
        let answers = (self.renew)(&requests);
        let latency = started.elapsed();
        // Read only when the call succeeded, so its count is the answers'.
        let missing = Error::Storage(format!(
            "the backend answered {} of {} batched renewals",
            answers.as_ref().map_or(batch.len(), Vec::len),
            batch.len()
        ));
        for (index, lease) in batch.iter().enumerate() {
            let answer = match &answers {
                Ok(answers) => answers
                    .get(index)
                    .map_or(Err(&missing), |answer| answer.as_ref().map(|_| ())),
                Err(error) => Err(error),
            };
            let outcome = (self.classify)(lease.token, lease.operation, latency, answer);
            lease.settle(outcome, self.grace);
        }
    }
}

impl LeaseRenewals {
    /// A hub renewing through `renew` every `interval`, marking a lease lost
    /// once its renewals failed for `grace`. No worker runs until the first
    /// lease registers.
    pub(crate) fn new(
        clock: Arc<dyn Clock>,
        interval: Duration,
        grace: Duration,
        renew: BatchRenew,
        classify: Classify,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                renew,
                classify,
                clock,
                interval,
                grace,
                leases: Mutex::new(Leases::default()),
                changed: Condvar::new(),
                broken: AtomicBool::new(false),
            }),
            worker: Mutex::new(None),
        }
    }

    /// Registers `token` for renewal from the next tick on, measuring its
    /// grace window from `window` when it replaces a stopped registration
    /// and, with a healthy callback mutex, invokes `on_lost` once on the worker,
    /// when the loss rule marks the lease lost.
    ///
    /// # Errors
    ///
    /// A worker-start I/O error, or terminal poisoned bookkeeping.
    /// Poisoned bookkeeping is never inspected or repaired. A failed start
    /// leaves nothing registered if bookkeeping remains healthy.
    pub(crate) fn register(
        &self,
        token: TrialOwnerToken,
        operation: OperationId,
        window: Option<GraceWindow>,
        on_lost: impl FnOnce() + Send + 'static,
    ) -> io::Result<LeaseRenewal> {
        let lease = Arc::new(Lease {
            name: format!("atune-trial-lease-{}", token.trial_id().get()),
            token,
            operation,
            window: window.unwrap_or_else(GraceWindow::start),
            lost: AtomicBool::new(false),
            fenced: AtomicBool::new(false),
            on_lost: Mutex::new(Some(Box::new(on_lost))),
        });
        let Some(mut worker) = lock(&self.worker) else {
            self.shared.break_worker();
            return Err(poisoned_renewals());
        };
        let Some(mut leases) = self.shared.leases() else {
            return Err(poisoned_renewals());
        };
        let key = leases.next_key;
        leases.next_key += 1;
        leases.live.insert(key, Arc::clone(&lease));
        let start = !leases.worker_running;
        leases.worker_running = true;
        drop(leases);
        if start && let Err(error) = self.start_worker(&mut worker) {
            if let Some(mut leases) = self.shared.leases() {
                leases.live.remove(&key);
                leases.worker_running = false;
            }
            return Err(error);
        }
        Ok(LeaseRenewal {
            shared: Arc::clone(&self.shared),
            key,
            lease,
            registered: true,
        })
    }

    /// Joins the worker that last exited and starts a fresh one.
    fn start_worker(&self, worker: &mut Option<JoinHandle<()>>) -> io::Result<()> {
        if let Some(exited) = worker.take() {
            // A worker that panicked already marked its leases lost.
            let _ = exited.join();
        }
        #[cfg(test)]
        if FAIL_NEXT_SPAWN.replace(false) {
            return Err(io::Error::other("injected worker start failure"));
        }
        let shared = Arc::clone(&self.shared);
        *worker = Some(
            thread::Builder::new()
                .name("atune-trial-leases".into())
                .spawn(move || shared.run())?,
        );
        Ok(())
    }
}

impl Drop for LeaseRenewals {
    fn drop(&mut self) {
        let Some(mut leases) = self.shared.leases() else {
            return;
        };
        leases.shutdown = true;
        drop(leases);
        self.shared.changed.notify_all();
        let Ok(worker) = self.worker.get_mut() else {
            self.shared.break_worker();
            return;
        };
        if let Some(worker) = worker.take()
            && !self.shared.is_broken()
        {
            let _ = worker.join();
        }
    }
}

/// One lease's registration with its handle's [`LeaseRenewals`].
pub(crate) struct LeaseRenewal {
    shared: Arc<Shared>,
    key: u64,
    lease: Arc<Lease>,
    registered: bool,
}

impl Debug for LeaseRenewal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("LeaseRenewal")
            .field("trial", &self.lease.token.trial_id())
            .field("lost", &self.is_lost())
            .field("fenced", &self.is_fenced())
            .field("registered", &self.registered)
            .finish_non_exhaustive()
    }
}

impl LeaseRenewal {
    /// The grace window this lease measures from, for a replacement
    /// registration after a stop.
    pub(crate) fn grace_window(&self) -> GraceWindow {
        self.lease.window.clone()
    }

    /// Whether the lease was marked lost or its renewal bookkeeping is terminal.
    pub(crate) fn is_lost(&self) -> bool {
        self.lease.lost.load(Ordering::SeqCst) || self.shared.is_broken()
    }

    /// Whether the backend proved the lease fenced by another owner, as
    /// opposed to a loss inferred from an expired grace window or a broken
    /// worker. A fenced lease is also [lost](Self::is_lost).
    pub(crate) fn is_fenced(&self) -> bool {
        self.lease.fenced.load(Ordering::SeqCst)
    }

    /// Whether the registration has not been [stopped](Self::stop) yet.
    pub(crate) const fn is_running(&self) -> bool {
        self.registered
    }

    /// Marks the lease lost, for an owner that cannot register the
    /// replacement meant to follow this stopped one.
    pub(crate) fn mark_lost(&self) {
        self.lease.lost.store(true, Ordering::SeqCst);
    }

    /// Leaves the batch and, with healthy bookkeeping, waits for settlement so
    /// no renewal of this lease runs after this returns. Idempotent.
    ///
    /// On poisoned bookkeeping, marks the lease lost and returns without
    /// waiting. A renewal or settlement already in progress may outlive this call.
    pub(crate) fn stop(&mut self) {
        if !self.registered {
            return;
        }
        self.registered = false;
        let Some(mut leases) = self.shared.leases() else {
            self.mark_lost();
            return;
        };
        leases.live.remove(&self.key);
        self.shared.changed.notify_all();
        while leases.in_flight {
            // Poison notifies no condvar, so a timed wait rechecks it while the
            // backend has not settled the batch.
            let waited = self.shared.changed.wait_timeout(leases, POISON_POLL);
            let Some(next) = self.shared.rewait(waited) else {
                self.mark_lost();
                return;
            };
            leases = next;
        }
    }
}

impl Drop for LeaseRenewal {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::{BatchRenew, LeaseRenewal, LeaseRenewals};
    use crate::clock::ManualClock;
    use crate::error::{Error, Result};
    use crate::id::{TrialId, WorkerId};
    use crate::storage::{LeaseObservation, RenewRequest, TrialOwnerToken};
    use crate::study::renewer::Renewal;
    use crate::telemetry::OperationId;
    use crate::trial::TrialState;
    use core::result;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::TryRecvError;
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    const TICK: Duration = Duration::from_millis(1);
    /// Effectively infinite for a test: a failure streak never outlasts it.
    const NEVER: Duration = Duration::from_hours(24);
    /// Diagnostic bound for a hung worker, never a pass condition.
    const DIAGNOSTIC: Duration = Duration::from_mins(1);

    fn classify(
        _token: TrialOwnerToken,
        _operation: OperationId,
        _latency: Duration,
        answer: result::Result<(), &Error>,
    ) -> Renewal {
        match answer {
            Ok(()) => Renewal::Renewed,
            Err(Error::LeaseLost) => Renewal::Lost,
            Err(_) => Renewal::Failed,
        }
    }

    fn hub(grace: Duration, renew: BatchRenew) -> LeaseRenewals {
        LeaseRenewals::new(Arc::new(ManualClock::new(42)), TICK, grace, renew, classify)
    }

    fn token(trial: u64) -> TrialOwnerToken {
        TrialOwnerToken::new(TrialId::new(trial), WorkerId::new(trial), 1)
    }

    fn observation(request: &RenewRequest) -> LeaseObservation {
        LeaseObservation::new(
            request.token.trial_id(),
            TrialState::Running,
            Some(request.token.worker()),
            request.token.epoch(),
            Some(request.heartbeat_millis),
            2,
        )
    }

    /// Answers each batch request by request and reports every batch's trials.
    fn answering(
        answer: impl Fn(&RenewRequest) -> Result<LeaseObservation> + Send + Sync + 'static,
    ) -> (BatchRenew, mpsc::Receiver<Vec<RenewRequest>>) {
        let (batches, seen) = mpsc::channel();
        let renew: BatchRenew = Arc::new(move |requests: &[RenewRequest]| {
            let _ = batches.send(requests.to_vec());
            Ok(requests.iter().map(&answer).collect())
        });
        (renew, seen)
    }

    /// Blocks until a batch satisfying `done` arrives.
    fn wait_for_batch(
        seen: &mpsc::Receiver<Vec<RenewRequest>>,
        done: impl Fn(&[RenewRequest]) -> bool,
    ) {
        loop {
            let batch = seen
                .recv_timeout(DIAGNOSTIC)
                .expect("diagnostic timeout: the worker stopped renewing");
            if done(&batch) {
                return;
            }
        }
    }

    fn trials(batch: &[RenewRequest]) -> Vec<u64> {
        batch
            .iter()
            .map(|request| request.token.trial_id().get())
            .collect()
    }

    /// Registers `trial`, counting its `on_lost` runs in `lost_calls`.
    fn register(hub: &LeaseRenewals, trial: u64, lost_calls: &Arc<AtomicUsize>) -> LeaseRenewal {
        let lost_calls = Arc::clone(lost_calls);
        hub.register(
            token(trial),
            OperationId::new(100 + trial),
            None,
            move || {
                lost_calls.fetch_add(1, Ordering::SeqCst);
            },
        )
        .unwrap()
    }

    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + DIAGNOSTIC;
        while !done() {
            assert!(Instant::now() < deadline, "diagnostic timeout: {what}");
            thread::yield_now();
        }
    }

    fn worker_running(hub: &LeaseRenewals) -> bool {
        format!("{hub:?}").contains("worker_running: true")
    }

    #[test]
    fn one_batch_renews_every_lease_and_each_settles_with_its_own_answer() {
        let (renew, seen) = answering(|request| {
            if request.token.trial_id().get() == 2 {
                Err(Error::LeaseLost)
            } else {
                Ok(observation(request))
            }
        });
        let hub = hub(NEVER, renew);
        let lost_calls = Arc::new(AtomicUsize::new(0));
        let mut leases: Vec<_> = (1..=3)
            .map(|trial| register(&hub, trial, &lost_calls))
            .collect();

        wait_for_batch(&seen, |batch| trials(batch) == [1, 2, 3]);
        wait_for_batch(&seen, |batch| trials(batch) == [1, 3]);

        let lost: Vec<_> = leases
            .iter()
            .map(|lease| (lease.is_lost(), lease.is_fenced()))
            .collect();
        assert_eq!(lost, [(false, false), (true, true), (false, false)]);
        assert_eq!(lost_calls.load(Ordering::SeqCst), 1, "on_lost runs once");
        let batch = seen.recv_timeout(DIAGNOSTIC).unwrap();
        assert_eq!(trials(&batch), [1, 3], "a lost lease leaves the batch");
        for request in &batch {
            assert_eq!(request.heartbeat_millis, 42, "the hub's clock");
            assert_eq!(
                request.operation,
                OperationId::new(100 + request.token.trial_id().get())
            );
        }
        assert!(leases.iter().all(LeaseRenewal::is_running));
        for lease in &mut leases {
            lease.stop();
            assert!(!lease.is_running());
        }
    }

    #[test]
    fn a_failed_call_is_every_leases_attempt() {
        for (error, fenced) in [(|| Error::LeaseLost) as fn() -> Error, || {
            Error::Storage("injected batch fault".into())
        }]
        .into_iter()
        .zip([true, false])
        {
            let renew: BatchRenew = Arc::new(move |_: &[RenewRequest]| Err(error()));
            let hub = hub(Duration::ZERO, renew);
            let lost_calls = Arc::new(AtomicUsize::new(0));
            let leases = [1, 2].map(|trial| register(&hub, trial, &lost_calls));
            wait_until("both leases lost", || {
                lost_calls.load(Ordering::SeqCst) == 2
            });
            for lease in &leases {
                assert!(lease.is_lost());
                assert_eq!(lease.is_fenced(), fenced, "fenced only on proof");
            }
        }
    }

    #[test]
    fn a_missing_answer_is_a_failed_attempt() {
        for (grace, lost) in [(Duration::ZERO, true), (NEVER, false)] {
            let (batches, seen) = mpsc::channel();
            let renew: BatchRenew = Arc::new(move |requests: &[RenewRequest]| {
                let _ = batches.send(requests.to_vec());
                Ok(requests
                    .iter()
                    .take(1)
                    .map(|request| Ok(observation(request)))
                    .collect())
            });
            let hub = hub(grace, renew);
            let lost_calls = Arc::new(AtomicUsize::new(0));
            let leases = [1, 2].map(|trial| register(&hub, trial, &lost_calls));
            wait_for_batch(&seen, |batch| batch.len() == 2);
            wait_for_batch(&seen, |_| true);
            assert!(!leases[0].is_lost(), "the answered lease renewed");
            assert_eq!(leases[1].is_lost(), lost, "grace {grace:?}");
            assert!(!leases[1].is_fenced(), "a missing answer proves nothing");
        }
    }

    /// The worker waits one interval between batches, so a lease renews once
    /// per tick rather than as fast as the backend answers.
    #[test]
    fn batches_are_one_interval_apart() {
        let interval = Duration::from_millis(20);
        let (renew, seen) = answering(|request| Ok(observation(request)));
        let hub = LeaseRenewals::new(
            Arc::new(ManualClock::new(0)),
            interval,
            NEVER,
            renew,
            classify,
        );
        let _lease = register(&hub, 1, &Arc::new(AtomicUsize::new(0)));
        wait_for_batch(&seen, |_| true);
        let mut previous = Instant::now();
        for _ in 0..3 {
            wait_for_batch(&seen, |_| true);
            let now = Instant::now();
            assert!(
                now - previous >= interval / 2,
                "batches {:?} apart, the interval is {interval:?}",
                now - previous
            );
            previous = now;
        }
    }

    /// `stop` returns only once the batch in flight settled, so the answer it
    /// brings applies before `stop` returns and no renewal follows.
    #[test]
    fn stop_waits_for_the_batch_in_flight() {
        let (entered, entry) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let released = Mutex::new(released);
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&calls);
        let renew: BatchRenew = Arc::new(move |requests: &[RenewRequest]| {
            counted.fetch_add(1, Ordering::SeqCst);
            let _ = entered.send(());
            let _ = released.lock().unwrap().recv();
            Ok(requests.iter().map(|_| Err(Error::LeaseLost)).collect())
        });
        let hub = hub(NEVER, renew);
        let mut lease = register(&hub, 1, &Arc::new(AtomicUsize::new(0)));
        entry.recv_timeout(DIAGNOSTIC).unwrap();

        let stopper = thread::spawn(move || {
            lease.stop();
            lease.is_fenced()
        });
        wait_until("the stopped lease leaves the batch", || {
            format!("{hub:?}").contains("leases: 0")
        });
        release.send(()).unwrap();
        assert!(
            stopper.join().unwrap(),
            "stop returned before the batch in flight settled"
        );
        wait_until("the worker exits without leases", || !worker_running(&hub));
        assert_eq!(calls.load(Ordering::SeqCst), 1, "no renewal after stop");
    }

    /// The worker exits once its last lease leaves, and the next registration
    /// starts a fresh one.
    #[test]
    fn the_worker_exits_without_leases_and_restarts_for_the_next() {
        let (renew, seen) = answering(|request| Ok(observation(request)));
        let hub = hub(NEVER, renew);
        let lost_calls = Arc::new(AtomicUsize::new(0));
        let mut first = register(&hub, 1, &lost_calls);
        wait_for_batch(&seen, |batch| trials(batch) == [1]);
        first.stop();
        wait_until("the worker exits", || !worker_running(&hub));
        while seen.try_recv().is_ok() {}

        let _second = register(&hub, 2, &lost_calls);
        assert!(worker_running(&hub));
        wait_for_batch(&seen, |batch| trials(batch) == [2]);
        assert_eq!(lost_calls.load(Ordering::SeqCst), 0);
    }

    /// A worker that panics marks every lease of its batch lost, without
    /// fencing it or running its `on_lost`; the next registration renews.
    #[test]
    fn a_worker_panic_marks_every_lease_lost_without_on_lost() {
        let panicked = Arc::new(AtomicBool::new(false));
        let once = Arc::clone(&panicked);
        let (batches, seen) = mpsc::channel();
        let renew: BatchRenew = Arc::new(move |requests: &[RenewRequest]| {
            assert!(once.swap(true, Ordering::SeqCst), "injected worker panic");
            let _ = batches.send(requests.to_vec());
            Ok(requests
                .iter()
                .map(|request| Ok(observation(request)))
                .collect())
        });
        let hub = hub(NEVER, renew);
        let lost_calls = Arc::new(AtomicUsize::new(0));
        let mut leases = [1, 2].map(|trial| register(&hub, trial, &lost_calls));
        wait_until("the panic marks both leases lost", || {
            leases.iter().all(LeaseRenewal::is_lost)
        });
        assert!(leases.iter().all(|lease| !lease.is_fenced()));
        assert_eq!(lost_calls.load(Ordering::SeqCst), 0);
        for lease in &mut leases {
            lease.stop();
        }

        let next = register(&hub, 3, &lost_calls);
        wait_for_batch(&seen, |batch| trials(batch) == [3]);
        assert!(!next.is_lost());
    }

    /// a replacement registration continues its stopped predecessor's
    /// grace window, so its first failed attempt after the window expired
    /// marks the lease lost.
    #[test]
    fn a_replacement_registration_keeps_the_stopped_window() {
        let grace = Duration::from_millis(50);
        let failing = Arc::new(AtomicBool::new(false));
        let fail = Arc::clone(&failing);
        let (renew, seen) = answering(move |request| {
            if fail.load(Ordering::SeqCst) {
                Err(Error::Storage("injected renewal fault".into()))
            } else {
                Ok(observation(request))
            }
        });
        let hub = hub(grace, renew);
        let mut first = register(&hub, 1, &Arc::new(AtomicUsize::new(0)));
        wait_for_batch(&seen, |_| true);
        first.stop();
        let window = first.grace_window();
        thread::sleep(grace * 2);
        failing.store(true, Ordering::SeqCst);
        while seen.try_recv().is_ok() {}

        let lost_calls = Arc::new(AtomicUsize::new(0));
        let on_lost = Arc::clone(&lost_calls);
        let second = hub
            .register(token(1), OperationId::NONE, Some(window), move || {
                on_lost.fetch_add(1, Ordering::SeqCst);
            })
            .unwrap();
        wait_until("the replacement runs its on_lost", || {
            lost_calls.load(Ordering::SeqCst) == 1
        });
        assert!(second.is_lost());
        assert!(!second.is_fenced());
        assert_eq!(seen.try_iter().count(), 1, "its first failed attempt");
    }

    /// A worker that cannot start leaves nothing registered, and the next
    /// registration starts one.
    #[test]
    fn a_worker_that_cannot_start_registers_nothing() {
        let (renew, seen) = answering(|request| Ok(observation(request)));
        let hub = hub(NEVER, renew);
        super::fail_next_spawn();
        let refused = hub.register(token(1), OperationId::NONE, None, || {});
        assert!(refused.is_err(), "the injected start failure is reported");
        assert!(format!("{hub:?}").contains("leases: 0"));
        assert!(!worker_running(&hub));

        let _lease = register(&hub, 2, &Arc::new(AtomicUsize::new(0)));
        wait_for_batch(&seen, |batch| trials(batch) == [2]);
    }

    /// Dropping the hub joins its worker even while a registration is still
    /// alive: once that registration goes too, nothing holds the backend.
    #[test]
    fn dropping_the_hub_joins_its_worker() {
        let (renew, seen) = answering(|request| Ok(observation(request)));
        let hub = hub(NEVER, renew);
        let lease = register(&hub, 1, &Arc::new(AtomicUsize::new(0)));
        wait_for_batch(&seen, |_| true);
        drop(hub);
        assert!(!lease.is_lost(), "a shutdown is no loss");
        drop(lease);
        while seen.try_recv().is_ok() {}
        assert_eq!(
            seen.try_recv(),
            Err(TryRecvError::Disconnected),
            "the worker outlived its hub"
        );
    }

    /// Poison is terminal inferred loss, never permission to read the
    /// registry through it.
    #[test]
    fn a_poisoned_registry_loses_leases_without_reading_it() {
        let (renew, _seen) = answering(|request| Ok(observation(request)));
        let hub = LeaseRenewals::new(Arc::new(ManualClock::new(0)), NEVER, NEVER, renew, classify);
        let lost_calls = Arc::new(AtomicUsize::new(0));
        let mut lease = register(&hub, 1, &lost_calls);

        thread::scope(|scope| {
            let shared = &hub.shared;
            let poisoner = scope.spawn(move || {
                let _guard = shared.leases.lock().unwrap();
                panic!("injected registry poison");
            });
            assert!(poisoner.join().is_err(), "the poisoner panics");
        });

        assert!(
            lease.is_lost(),
            "poison must be observable as inferred loss"
        );
        assert!(
            !lease.is_fenced(),
            "poison proves nothing about the backend"
        );
        assert!(format!("{hub:?}").contains("poisoned"), "{hub:?}");
        assert!(
            hub.register(token(2), OperationId::NONE, None, || {})
                .is_err(),
            "a poisoned registry refuses new leases"
        );
        assert!(
            format!("{hub:?}").contains("broken: true"),
            "the refusal publishes terminal failure: {hub:?}"
        );
        lease.stop();
        assert!(!lease.is_running(), "a stopped lease no longer runs");
        assert_eq!(
            lost_calls.load(Ordering::SeqCst),
            0,
            "no callback ran through poison"
        );
    }
}
