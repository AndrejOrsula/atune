//! Leader/follower group commit across concurrent calls of one journal
//! handle.
//!
//! Every mutation of a [`JournalStorage`](super::JournalStorage) queues here
//! as a [`Job`]. The caller that finds no leader leads: it runs rounds, each
//! taking every job queued at its start under one append lock, planning them
//! in arrival order against memory and publishing their records as one
//! extent with one sync for the group, until its own job is answered. Every
//! other caller waits on its own channel for its answer, or for the word that
//! it leads next. With healthy bookkeeping, a leader that returns or unwinds
//! hands the lead to the job then at the front of the queue, so a queued job
//! always has a leader, and a job a panicking leader drops disconnects its
//! caller's channel instead of leaving it waiting.
//!
//! Poison terminates use of the queue. Waiting callers detect it independently
//! and return an error instead of relying on handoff or queue draining. An
//! admitted request with no known answer has an uncertain outcome: publication
//! already in progress can still finish.

use super::record::Op;
use super::state::JournalState;
use crate::error::{Error, Result};
#[cfg(test)]
use std::cell::Cell;
use std::collections::VecDeque;
use std::fmt::{Debug, Formatter};
#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;
use std::{fmt, mem};

/// The interval for checking poison, which does not notify per-request channels.
const POISON_POLL: Duration = Duration::from_millis(100);

/// The admission error for terminal queue bookkeeping.
fn poisoned_queue() -> Error {
    Error::Storage("journal: writer queue is poisoned".into())
}

/// The unknown outcome of an admitted request after terminal queue bookkeeping.
fn unresolved_poisoned_queue() -> Error {
    Error::OutcomeUncertain(
        "journal: writer queue is poisoned; this submitted call has no known answer".into(),
    )
}

#[cfg(test)]
std::thread_local! {
    /// Durable publications that carried a record of this thread's calls,
    /// whichever thread led them.
    static CARRIED: Cell<usize> = const { Cell::new(0) };
}

/// The durable publications that carried a record of this thread's calls
/// since the last call: with concurrent writers, the leader that
/// renames a head is not always the caller whose record it carries, so
/// [`take_publications`](super::log::take_publications) no longer counts what
/// one caller's writes cost.
#[cfg(test)]
pub(super) fn take_carried() -> usize {
    CARRIED.replace(0)
}

/// What a queued caller is told on its channel.
enum Message<T> {
    /// Its job is at the front of the queue and nobody leads: it leads now.
    Lead,
    /// Its job's answer.
    Answer(Result<T>),
}

/// A queued job, as a round holds it.
pub(super) type Queued = Box<dyn Job>;

/// One caller's queued mutations, as the leader that plans them sees them.
pub(super) trait Job: Send {
    /// Runs the job's next plan against `state` at `now`, unless the job is
    /// [`finished`](Self::finished), and returns the record it wants. `None`
    /// for a plan that wants none, as a lost race, or that refused, which
    /// finishes the job. The plan's value stays pending until
    /// [`keep`](Self::keep).
    fn plan(&mut self, state: &JournalState, now: u64) -> Option<Op>;

    /// Keeps the pending value: its record is grouped or published, or it
    /// planned none. A plan whose value is not kept runs again later.
    fn keep(&mut self);

    /// Ends the job with `error` as its answer.
    fn refuse(&mut self, error: Error);

    /// Whether the job has no plan left to run.
    fn finished(&self) -> bool;

    /// Tells the job's caller that it leads; `false` when the caller is gone.
    fn lead(&self) -> bool;

    /// Sends the job's answer: the values it kept or its refusal, or, given
    /// `failure`, a copy of the error that failed its round.
    fn answer(self: Box<Self>, failure: Option<&Error>);

    /// Ends a round that touched the job: counts one publication for it if
    /// the round `published` a record the job kept.
    #[cfg(test)]
    fn carried(&mut self, published: bool);
}

/// A [`Job`] of plans that each return a `T`, answered with their values in
/// order or with the first refusal, as one call per plan would be.
struct Request<T, P> {
    /// The plans not yet kept, the next first.
    plans: VecDeque<P>,
    /// The values of the plans kept so far.
    values: Vec<T>,
    /// The value of the plan last run, until it is kept.
    pending: Option<T>,
    /// The error that ended the job.
    refused: Option<Error>,
    /// The caller's channel.
    reply: Sender<Message<Vec<T>>>,
    /// Whether the plan last run planned a record.
    #[cfg(test)]
    record_pending: bool,
    /// Whether the round now running holds a record this job kept.
    #[cfg(test)]
    record_kept: bool,
    /// The publications that carried this job's records, for its caller.
    #[cfg(test)]
    carried: Arc<AtomicUsize>,
}

impl<T, P> Job for Request<T, P>
where
    T: Send,
    P: Fn(&JournalState, u64) -> Result<(Option<Op>, T)> + Send,
{
    fn plan(&mut self, state: &JournalState, now: u64) -> Option<Op> {
        let plan = self.plans.front().filter(|_| self.refused.is_none())?;
        match plan(state, now) {
            Ok((op, value)) => {
                self.pending = Some(value);
                #[cfg(test)]
                {
                    self.record_pending = op.is_some();
                }
                op
            }
            Err(error) => {
                self.refuse(error);
                None
            }
        }
    }

    fn keep(&mut self) {
        self.plans.pop_front();
        self.values.extend(self.pending.take());
        #[cfg(test)]
        {
            self.record_kept |= self.record_pending;
        }
    }

    fn refuse(&mut self, error: Error) {
        self.refused = Some(error);
    }

    fn finished(&self) -> bool {
        self.refused.is_some() || self.plans.is_empty()
    }

    fn lead(&self) -> bool {
        self.reply.send(Message::Lead).is_ok()
    }

    fn answer(self: Box<Self>, failure: Option<&Error>) {
        let Self {
            values,
            refused,
            reply,
            ..
        } = *self;
        let answer = match (failure, refused) {
            (Some(failure), _) => Err(replicate(failure)),
            (None, Some(refused)) => Err(refused),
            (None, None) => Ok(values),
        };
        // A caller that is gone has nobody left to tell.
        let _ = reply.send(Message::Answer(answer));
    }

    #[cfg(test)]
    fn carried(&mut self, published: bool) {
        if mem::take(&mut self.record_kept) && published {
            self.carried.fetch_add(1, atomic::Ordering::Relaxed);
        }
    }
}

/// The queue of one handle's mutations and whether a caller leads it.
#[derive(Default)]
struct Queue {
    /// Jobs in arrival order. A job leaves the queue when a round takes it,
    /// and returns to its front when the round leaves it unfinished.
    jobs: VecDeque<Queued>,
    /// Whether a caller leads. With healthy bookkeeping, only an empty queue
    /// has no leader.
    leading: bool,
}

/// The writers of one journal handle, queued for its leader.
#[derive(Default)]
pub(super) struct Writers {
    /// The queue, held only to queue, take, return or hand off jobs.
    queue: Mutex<Queue>,
}

impl Debug for Writers {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self.lock() {
            Ok(queue) => f
                .debug_struct("Writers")
                .field("queued", &queue.jobs.len())
                .field("leading", &queue.leading)
                .finish(),
            Err(_) => f
                .debug_struct("Writers")
                .field("queue", &"poisoned")
                .finish(),
        }
    }
}

impl Writers {
    /// Locks the queue only while it is healthy.
    ///
    /// Poison is terminal; its protected value is never recovered.
    fn lock(&self) -> Result<MutexGuard<'_, Queue>> {
        self.queue.lock().map_err(|_| poisoned_queue())
    }

    /// Runs `plans` as one job: the result of one call per plan in order,
    /// stopping at the first refusal. The caller leads when nobody does,
    /// running `lead_round` until its own job is answered, and otherwise
    /// waits for its answer or for the lead.
    ///
    /// # Errors
    ///
    /// The first plan's refusal, a round failure, or [`Error::Storage`] if the
    /// queue refuses admission or the leader drops the job unanswered.
    /// An admitted request with no known answer when queue poison is observed
    /// returns [`Error::OutcomeUncertain`]: another leader may already be
    /// publishing it.
    pub(super) fn submit<T, P>(&self, plans: VecDeque<P>, lead_round: impl Fn()) -> Result<Vec<T>>
    where
        T: Send + 'static,
        P: Fn(&JournalState, u64) -> Result<(Option<Op>, T)> + Send + 'static,
    {
        let (reply, answers) = mpsc::channel();
        #[cfg(test)]
        let carried = Arc::default();
        let job = Request {
            plans,
            values: Vec::new(),
            pending: None,
            refused: None,
            reply,
            #[cfg(test)]
            record_pending: false,
            #[cfg(test)]
            record_kept: false,
            #[cfg(test)]
            carried: Arc::clone(&carried),
        };
        #[cfg(test)]
        let _credit = Credit(carried);
        if !self.enqueue(Box::new(job))
            && let Some(answer) = self.await_lead(&answers)
        {
            return answer;
        }
        self.lead(&answers, lead_round)
    }

    /// Waits for a follower's answer or for the lead, whichever comes first;
    /// `None` means the caller now leads.
    fn await_lead<T>(&self, answers: &Receiver<Message<Vec<T>>>) -> Option<Result<Vec<T>>> {
        loop {
            match answers.recv_timeout(POISON_POLL) {
                Ok(Message::Answer(answer)) => return Some(answer),
                Ok(Message::Lead) => return None,
                Err(RecvTimeoutError::Disconnected) => return Some(Err(abandoned())),
                Err(RecvTimeoutError::Timeout) if self.queue.is_poisoned() => {
                    return Some(Err(unresolved_poisoned_queue()));
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }

    /// Runs `lead_round` until the leader's own job is answered, handing the
    /// lead off when it returns.
    fn lead<T>(
        &self,
        answers: &Receiver<Message<Vec<T>>>,
        lead_round: impl Fn(),
    ) -> Result<Vec<T>> {
        let _leadership = Leadership(self);
        loop {
            match answers.try_recv() {
                Ok(Message::Answer(answer)) => return answer,
                Ok(Message::Lead) | Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => return Err(abandoned()),
            }
            if self.queue.is_poisoned() {
                return Err(unresolved_poisoned_queue());
            }
            lead_round();
        }
    }

    /// Queues `job` and returns whether its caller leads.
    ///
    /// On poison, answers the still-local job with a storage error and returns
    /// `false`, so the caller receives that answer instead of leading.
    fn enqueue(&self, job: Queued) -> bool {
        let mut queue = match self.lock() {
            Ok(queue) => queue,
            Err(error) => {
                job.answer(Some(&error));
                return false;
            }
        };
        queue.jobs.push_back(job);
        !mem::replace(&mut queue.leading, true)
    }

    /// Takes every queued job for a round, or none if the queue is poisoned.
    ///
    /// The submitting leader independently observes poison before another round.
    pub(super) fn take_all(&self) -> VecDeque<Queued> {
        match self.lock() {
            Ok(mut queue) => mem::take(&mut queue.jobs),
            Err(_) => VecDeque::new(),
        }
    }

    /// Returns unfinished jobs ahead of new arrivals.
    ///
    /// If the queue is poisoned, refuses these detached jobs instead. No
    /// protected jobs are retrieved from the poisoned queue.
    pub(super) fn put_back(&self, jobs: VecDeque<Queued>) {
        match self.lock() {
            Ok(mut queue) => {
                let arrived = mem::replace(&mut queue.jobs, jobs);
                queue.jobs.extend(arrived);
            }
            Err(error) => {
                for job in jobs {
                    job.answer(Some(&error));
                }
            }
        }
    }

    /// Passes the lead to the caller of the job at the front of the queue,
    /// dropping jobs whose callers are gone, or leaves nobody leading an
    /// empty queue. Does nothing if the queue is terminal.
    fn hand_off(&self) {
        let Ok(mut queue) = self.lock() else {
            return;
        };
        while let Some(job) = queue.jobs.front() {
            if job.lead() {
                return;
            }
            queue.jobs.pop_front();
        }
        queue.leading = false;
    }

    /// The jobs queued now, or zero if unavailable. Test observation only.
    #[cfg(test)]
    pub(super) fn queued(&self) -> usize {
        self.lock().map_or(0, |queue| queue.jobs.len())
    }
}

/// Credits the caller's thread, when its call returns, with the
/// publications that carried its records.
#[cfg(test)]
struct Credit(Arc<AtomicUsize>);

#[cfg(test)]
impl Drop for Credit {
    fn drop(&mut self) {
        let carried = self.0.load(atomic::Ordering::Relaxed);
        CARRIED.set(CARRIED.get() + carried);
    }
}

/// The lead of one caller; dropping it hands it off while bookkeeping is healthy.
struct Leadership<'writers>(&'writers Writers);

impl Drop for Leadership<'_> {
    fn drop(&mut self) {
        self.0.hand_off();
    }
}

/// The answer of a caller whose job a leader dropped unanswered, which only
/// a panic while planning or publishing it does.
fn abandoned() -> Error {
    Error::Storage(
        "journal: the writer that took this call's mutation panicked before answering it".into(),
    )
}

/// A copy of `error`, one for each caller a failed round answers: the same
/// variant for the errors a round's lock, catch-up, planning or publication
/// returns, and [`Error::Storage`] with its message for any other.
pub(super) fn replicate(error: &Error) -> Error {
    match error {
        Error::LeaseLost => Error::LeaseLost,
        Error::OutcomeUncertain(detail) => Error::OutcomeUncertain(detail.clone()),
        Error::ResourceLimit { resource, limit } => Error::ResourceLimit {
            resource: resource.clone(),
            limit: *limit,
        },
        Error::Incompatible { param, reason } => Error::Incompatible {
            param: param.clone(),
            reason: reason.clone(),
        },
        Error::Storage(detail) => Error::Storage(detail.clone()),
        other => Error::Storage(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::{Error, Message, Request, Writers, replicate};
    use crate::error::Result;
    use crate::storage::journal::record::Op;
    use crate::storage::journal::state::JournalState;
    use std::cell::Cell;
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::mpsc::{self, Receiver};
    use std::{mem, thread};

    /// A plan that records nothing and answers `value`.
    type Plan = fn(&JournalState, u64) -> Result<(Option<Op>, u8)>;

    /// A job of one [`Plan`] and its caller's channel.
    type Pair = (Box<Request<u8, Plan>>, Receiver<Message<Vec<u8>>>);

    /// A queued job and its caller's channel.
    fn job() -> Pair {
        let (reply, answers) = mpsc::channel();
        let plans: VecDeque<Plan> =
            VecDeque::from([(|_: &JournalState, _: u64| Ok((None, 1))) as Plan]);
        let job = Request {
            plans,
            values: Vec::new(),
            pending: None,
            refused: None,
            reply,
            record_pending: false,
            record_kept: false,
            carried: Arc::default(),
        };
        (Box::new(job), answers)
    }

    /// A leader handing off skips the jobs whose callers are gone and passes
    /// the lead to the first caller still waiting.
    #[test]
    fn a_hand_off_skips_callers_that_are_gone() {
        let writers = Writers::default();
        let (gone, answers) = job();
        drop(answers);
        let (waiting, lead) = job();
        assert!(writers.enqueue(gone));
        assert!(!writers.enqueue(waiting));
        writers.hand_off();
        assert!(matches!(lead.try_recv(), Ok(Message::Lead)));
        assert_eq!(writers.queued(), 1);
        assert!(writers.lock().unwrap().leading);
    }

    /// A hand-off that finds only callers that are gone leaves nobody
    /// leading, so the next caller leads.
    #[test]
    fn a_hand_off_with_nobody_waiting_leaves_the_queue_unled() {
        let writers = Writers::default();
        let (gone, answers) = job();
        drop(answers);
        assert!(writers.enqueue(gone));
        writers.hand_off();
        assert_eq!(writers.queued(), 0);
        assert!(writers.enqueue(job().0), "the next caller leads");
        assert_eq!(
            format!("{writers:?}"),
            "Writers { queued: 1, leading: true }"
        );
    }

    /// Jobs a round returns go back ahead of the ones that arrived during it.
    #[test]
    fn returned_jobs_go_back_ahead_of_new_arrivals() {
        let writers = Writers::default();
        let (first, first_answers) = job();
        let (arrived, arrived_answers) = job();
        assert!(writers.enqueue(first));
        let taken = writers.take_all();
        assert_eq!(writers.queued(), 0);
        assert!(!writers.enqueue(arrived));
        writers.put_back(taken);
        writers.hand_off();
        assert!(matches!(first_answers.try_recv(), Ok(Message::Lead)));
        assert!(arrived_answers.try_recv().is_err());
    }

    /// Each caller of a failed round gets its own copy of the error, with the
    /// variant callers match on.
    #[test]
    fn a_replicated_error_keeps_its_variant() {
        let limit = Error::ResourceLimit {
            resource: "journal bytes".into(),
            limit: 7,
        };
        let incompatible = Error::Incompatible {
            param: "x".into(),
            reason: "newer".into(),
        };
        for (error, expected) in [
            (Error::LeaseLost, "trial lease lost"),
            (Error::OutcomeUncertain("o".into()), "outcome uncertain: o"),
            (limit, "resource limit for journal bytes: 7"),
            (
                incompatible,
                "`x` is incompatible with the recorded data: newer",
            ),
            (Error::Storage("s".into()), "storage: s"),
        ] {
            let copy = replicate(&error);
            assert_eq!(mem::discriminant(&copy), mem::discriminant(&error));
            assert_eq!(copy.to_string(), expected);
        }
        let other = replicate(&Error::Conflict("c".into()));
        assert!(
            matches!(&other, Error::Storage(message) if message == "conflict: c"),
            "{other:?}"
        );
    }

    /// A poisoned queue refuses admission without running a leader round.
    #[test]
    fn a_poisoned_queue_refuses_a_new_writer() {
        let writers = Writers::default();
        thread::scope(|scope| {
            let writers = &writers;
            let poisoner = scope.spawn(move || {
                let _guard = writers.queue.lock().unwrap();
                panic!("injected queue poison");
            });
            assert!(poisoner.join().is_err(), "the poisoner panics");
        });

        let led = Cell::new(false);
        let plans: VecDeque<Plan> =
            VecDeque::from([(|_: &JournalState, _: u64| Ok((None, 7))) as Plan]);
        let result = writers.submit(plans, || {
            led.set(true);
            // Answers whatever a poison-blind queue admitted, so the old code
            // fails this test instead of hanging it.
            for job in writers.take_all() {
                job.answer(None);
            }
        });

        assert!(
            matches!(&result, Err(Error::Storage(detail)) if detail.contains("poisoned")),
            "{result:?}"
        );
        assert!(!led.get(), "a refused writer must not lead");
        assert!(format!("{writers:?}").contains("poisoned"), "{writers:?}");
    }
}
