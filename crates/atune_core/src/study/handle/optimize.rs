use super::{Error, Objective, Outcome, Result, Study, StudyEvent, TrialCtx};
use crate::telemetry::OperationId;
use crate::trial::TrialState;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
#[cfg(feature = "system")]
use std::time;

/// Maximum consecutive lost ask races tolerated by one optimize worker.
const MAX_CONSECUTIVE_LOST_RACES: u32 = 64;

/// Runs the objective. A panic unwinds through the sequential path, or through
/// the worker thread boundary when optimize is parallel.
pub(super) fn evaluate(objective: &dyn Objective, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    objective.evaluate(ctx)
}

/// Consecutive backpressure retries of `ask` that only yield before a worker
/// starts sleeping between attempts.
#[cfg(feature = "system")]
const BACKPRESSURE_YIELDS: u32 = 8;
/// The longest sleep between consecutive backpressure retries.
#[cfg(feature = "system")]
const BACKPRESSURE_MAX_SLEEP: time::Duration = time::Duration::from_millis(10);

/// How long a worker waits before retrying an `ask` that met backpressure for
/// the `retries`-th consecutive time: `None` yields, then the wait doubles from
/// 50 µs up to [`BACKPRESSURE_MAX_SLEEP`].
#[cfg(feature = "system")]
fn backpressure_backoff(retries: u32) -> Option<time::Duration> {
    let doublings = retries.checked_sub(BACKPRESSURE_YIELDS)?;
    let micros = 50_u64.saturating_mul(1_u64 << doublings.min(16));
    Some(time::Duration::from_micros(micros).min(BACKPRESSURE_MAX_SLEEP))
}

/// Waits out one backpressure retry: a yield first, then a capped exponential
/// sleep, so a worker repeatedly refused admission stops spinning a core.
/// Builds without `system` have no worker threads and only yield.
fn back_off(retries: u32) {
    #[cfg(feature = "system")]
    if let Some(wait) = backpressure_backoff(retries) {
        thread::sleep(wait);
        return;
    }
    let _ = retries;
    thread::yield_now();
}

/// One worker's consecutive refused `ask`s since it last started a trial.
#[derive(Debug, Default)]
struct AskRetries {
    /// Lost ask races, fatal past [`MAX_CONSECUTIVE_LOST_RACES`].
    lost: u32,
    /// Backpressure refusals, which lengthen the wait before the next `ask`.
    refused: u32,
}

impl AskRetries {
    /// Absorbs one refused `ask` that a retry may outlast, or hands back the
    /// error that ends the worker.
    fn absorb(&mut self, err: Error) -> Result<()> {
        match err {
            // Finalization callbacks reject seam admission immediately so a
            // callback may join a worker that touches this handle. This branch
            // retries only the pre-objective ask boundary; any already-running
            // objective still follows its normal terminal result path and is
            // never replayed here. Repeated refusals back off rather than spin.
            Error::Backpressure(_) => {
                back_off(self.refused);
                self.refused = self.refused.saturating_add(1);
                Ok(())
            }
            err if err.is_retryable() => {
                self.lost += 1;
                if self.lost > MAX_CONSECUTIVE_LOST_RACES {
                    return Err(err);
                }
                Ok(())
            }
            err => Err(err),
        }
    }
}

impl Study {
    /// Runs trials until the budget is spent.
    ///
    /// A convenience loop over ask/tell and nothing more — anything it can do,
    /// a caller can do by
    /// hand with [`ask`](Study::ask) and [`tell`](Study::tell).
    ///
    /// Sequential by default. With
    /// [`parallelism(n)`](crate::study::StudyBuilder::parallelism) and `n > 1`
    /// the trials run
    /// on [`std::thread::scope`], which needs the `system` feature; with
    /// `n == 1` the code path contains **no thread spawn at all**, which is
    /// what keeps `optimize` usable on `wasm32-unknown-unknown`.
    ///
    /// # What stops the loop
    ///
    /// | Condition | Result |
    /// |---|---|
    /// | budget spent | `Ok(())` |
    /// | [`Error::SpaceExhausted`] from the sampler | `Ok(())` — a grid search ends this way |
    /// | a failing objective | the trial is recorded `Failed` (and maybe retried); the loop continues |
    /// | a panicking objective | unwinds sequentially; parallel joins return `Err(..)` |
    /// | a storage or sampler fault | `Err(..)`, after the trial in flight is recorded |
    ///
    /// "Recorded" holds for successful terminal writes and for finalization
    /// fallbacks that can commit the trial's state without replacement effects.
    /// If the backend refuses every terminal write, the trial remains `Running`
    /// for stale-lease fail-over.
    ///
    /// A terminal that overlapped another sampler or scheduler call commits
    /// without draining its callbacks and effects. Once the workers join,
    /// `optimize` recovers those finalizations; when that creates a retry or
    /// fork child, the workers run again, under the same stop conditions, to
    /// evaluate it.
    ///
    /// # Panics in the objective
    ///
    /// A sequential objective panic unwinds through `optimize`. In parallel,
    /// it unwinds its worker; `optimize` joins every worker and returns an
    /// error if any worker panicked. A panicking objective is not converted
    /// into a trial outcome, so its trial remains `Running` for durable
    /// stale-lease fail-over. A profile compiled with `panic = "abort"` still
    /// aborts the process.
    ///
    /// # Determinism
    ///
    /// [Trial-number-indexed
    /// determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
    /// — trial *n* gets the same parameters however many workers ran
    /// — holds for a **stateless sampler with an empty template queue**. Both
    /// [`enqueue`](Study::enqueue) and a non-zero
    /// [`RetryPolicy`](crate::study::RetryPolicy) make the
    /// number-to-template mapping order-dependent, because *when* a template is
    /// queued is itself thread-scheduling dependent; such a study is
    /// **replayable** rather than **pre-determined**. Under `parallelism(1)`
    /// the mapping is fixed in both cases.
    ///
    /// # Errors
    ///
    /// The first fatal error any worker reports; the other workers finish the
    /// trial they hold first and then stop, rather than running out the
    /// remaining budget. A [`Error::LeaseLost`] while committing one trial is
    /// local to that trial, so its worker moves on. [`Error::Conflict`] if
    /// `parallelism > 1` was requested from a build without the `system`
    /// feature.
    pub fn optimize<F>(&self, objective: F) -> Result<()>
    where
        F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
    {
        self.optimize_with(&objective)
    }

    /// [`optimize`](Study::optimize) for an [`Objective`] that is not a closure.
    ///
    /// The general entry point, and the one both forms share: a hand-written
    /// `impl Objective`, a boxed trait object, an objective chosen at run time.
    /// [`optimize`](Study::optimize) exists alongside it purely so that a
    /// closure needs no type annotation — a bound of `impl Objective` gives the
    /// compiler nothing to infer a closure's argument type from, whereas a
    /// function-trait bound does.
    ///
    /// # Errors
    ///
    /// As [`optimize`](Study::optimize).
    pub fn optimize_with(&self, objective: &dyn Objective) -> Result<()> {
        // One run is one operation from the outside: the pair of events that
        // brackets it shares an id, so a consumer can measure the run without
        // matching on timestamps.
        let operation = OperationId::next();
        self.emit(StudyEvent::OptimizationStarted {
            study: self.id,
            worker: self.worker,
            parallelism: self.parallelism,
            operation,
        });
        let result = self.optimize_rounds(objective);
        self.emit(StudyEvent::OptimizationFinished {
            study: self.id,
            worker: self.worker,
            succeeded: result.is_ok(),
            operation,
        });
        result
    }

    /// Runs the workers, then recovers deferred finalizations, until a
    /// recovery pass queues no new work for asks.
    ///
    /// A terminal call that raced an in-flight seam callback may have
    /// committed a state-free outbox without becoming its drainer. All
    /// parallel workers have left their callbacks once they join, so a
    /// recovery pass closes that deferred handoff before optimize reports
    /// success. Replaying its effects can create a retry or fork child, or
    /// queue a paused trial's resume, after every worker has already stopped
    /// asking; the workers then run again so the child is evaluated, and the
    /// paused trial resumed, rather than left `Waiting` or `Paused`. Each
    /// further round needs queued work that did not exist before its
    /// recovery, so a round whose asks stop early (a cooperative stop, a
    /// deadline) ends the loop.
    fn optimize_rounds(&self, objective: &dyn Objective) -> Result<()> {
        loop {
            let result = self.run_workers(objective);
            let queued = self.queued_asks();
            let recovery = self.recover_finalizations();
            match (result, recovery) {
                (Ok(()), Ok(())) => {}
                (Ok(()), Err(error)) | (Err(error), _) => return Err(error),
            }
            if self.queued_asks()? <= queued? {
                return Ok(());
            }
        }
    }

    /// One round of workers: sequential, or on scoped threads.
    fn run_workers(&self, objective: &dyn Objective) -> Result<()> {
        if self.parallelism <= 1 {
            self.run_worker(objective, None)
        } else {
            #[cfg(feature = "system")]
            {
                self.optimize_scoped(objective)
            }
            #[cfg(not(feature = "system"))]
            {
                Err(Error::Conflict(format!(
                    "parallelism({}) needs threads, which this build does not have: enable the `system` feature or use parallelism(1)",
                    self.parallelism
                )))
            }
        }
    }

    /// How many durable retry/fork children and paused-trial resumes wait for
    /// this handle's asks.
    fn queued_asks(&self) -> Result<usize> {
        let replacements = self.lock_replacements()?.len();
        Ok(replacements.saturating_add(self.lock_resume_queue()?.len()))
    }

    /// `optimize` on scoped threads.
    ///
    /// Scoped rather than detached so the objective may borrow: no `'static`
    /// bound is imposed on user code.
    ///
    /// The workers share a stop flag. Any worker about to return an error sets
    /// it, and every worker checks it before asking for its next trial — so a
    /// fatal backend fault costs at most one further trial per worker instead of
    /// the whole remaining budget. For the RL workload that is hours rather
    /// than seconds of wasted compute.
    #[cfg(feature = "system")]
    fn optimize_scoped(&self, objective: &dyn Objective) -> Result<()> {
        let mut first_error = None;
        let stop = AtomicBool::new(false);
        thread::scope(|scope| {
            let handles: Vec<_> = (0..self.parallelism)
                .map(|_| {
                    let stop = &stop;
                    scope.spawn(move || {
                        let _stop_on_unwind = StopOnWorkerUnwind(stop);
                        self.run_worker(objective, Some(stop))
                    })
                })
                .collect();
            for handle in handles {
                let outcome = match handle.join() {
                    Ok(outcome) => outcome,
                    Err(_) => Err(Error::Storage("an optimize worker panicked".into())),
                };
                if let Err(err) = outcome
                    && first_error.is_none()
                {
                    first_error = Some(err);
                }
            }
        });
        first_error.map_or(Ok(()), Err)
    }

    /// One worker's loop: ask, evaluate, tell, repeat.
    ///
    /// `stop` is the shared cancellation flag of a parallel run (`None` for the
    /// sequential path, which has nobody to coordinate with). It is checked
    /// before each `ask` and set by this worker on the way out of an error, so
    /// the promise on [`optimize`](Study::optimize) — "the other workers finish
    /// the trial they hold first" — is true rather than aspirational.
    fn run_worker(&self, objective: &dyn Objective, stop: Option<&AtomicBool>) -> Result<()> {
        let result = self.worker_loop(objective, stop);
        if result.is_err()
            && let Some(stop) = stop
        {
            stop.store(true, Ordering::SeqCst);
        }
        result
    }

    /// The loop itself; [`run_worker`](Study::run_worker) wraps it to publish
    /// the stop flag on every exit path.
    fn worker_loop(&self, objective: &dyn Objective, stop: Option<&AtomicBool>) -> Result<()> {
        let mut retries = AskRetries::default();
        // Once another worker has failed, this one stops without claiming a
        // further slot. It holds nothing: the trial it held finished on the
        // previous iteration.
        while !stop.is_some_and(|stop| stop.load(Ordering::SeqCst)) {
            match self.ask() {
                Ok(Some(ctx)) => {
                    retries = AskRetries::default();
                    self.run_asked(objective, ctx)?;
                }
                // The budget is spent, or an exhaustive sampler has handed out
                // every point. Both are how a study ends, not how it fails.
                Ok(None) | Err(Error::SpaceExhausted) => return Ok(()),
                Err(err) => retries.absorb(err)?,
            }
        }
        Ok(())
    }

    /// Runs one asked trial; an error it returns ends this worker.
    ///
    /// The fenced terminal write decides whether this worker still owns its
    /// trial. A lost lease cannot commit that trial, but it is not a shared
    /// backend fault or a reason for sibling workers to stop spending the
    /// remaining budget. Backpressure after the trial left `Running` means its
    /// result is durable and only the finalization drain was deferred, to the
    /// claim's active owner or to the recovery that ends the round.
    fn run_asked(&self, objective: &dyn Objective, ctx: TrialCtx<'_>) -> Result<()> {
        let trial = ctx.meta().id;
        match self.run_trial(objective, ctx) {
            Ok(()) | Err(Error::LeaseLost) => Ok(()),
            Err(Error::Backpressure(_))
                if self.lifecycle()?.observe(trial)?.state() != TrialState::Running =>
            {
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    /// Evaluates one trial and tells the result.
    ///
    /// The **context** decides whether the trial was pruned or paused, not the
    /// objective's return value: a scheduler's
    /// [`Decision::Prune`](crate::scheduler::Decision::Prune) /
    /// [`Decision::Pause`](crate::scheduler::Decision::Pause) is recorded on
    /// the context by [`TrialCtx::report`], and an objective that discards that
    /// call's `Result` — `let _ = ctx.report(step, &[loss]);`, a common shape in
    /// a training loop — would otherwise run to completion and be told as
    /// `Complete` with a value the scheduler had already refused. Asking the
    /// context first is what makes the decision authoritative for both shapes,
    /// and it is what ASHA relies on.
    ///
    /// [`Fork`](crate::scheduler::Decision::Fork) requests do **not** stop the
    /// trial (they spawn a sibling). The tell records them as replacement
    /// effects in this trial's finalization intent, so the child trials
    /// materialize with its finalization, whatever its own fate.
    fn run_trial(&self, objective: &dyn Objective, mut ctx: TrialCtx<'_>) -> Result<()> {
        if self.protocol.fans() {
            return self.run_fan(objective, ctx);
        }
        let result = evaluate(objective, &mut ctx);
        // Tell the trial its own terminal (or paused) state first.
        if ctx.is_pruned() {
            self.tell_pruned(ctx)
        } else if ctx.is_paused() {
            self.tell_paused(ctx)
        } else {
            self.tell_result(ctx, result)
        }
    }

    /// Tells the objective's own `result`, for a trial whose context recorded
    /// neither a prune nor a pause.
    fn tell_result(&self, ctx: TrialCtx<'_>, result: Result<Outcome>) -> Result<()> {
        match result {
            Ok(outcome) => self.tell_shaped(ctx, outcome),
            Err(err) if err.is_pruned() => self.tell_pruned(ctx),
            Err(err) if err.is_paused() => self.tell_paused(ctx),
            Err(err) => self.fail_attempt(ctx, &err.to_string()),
        }
    }

    /// Tells `outcome` when it holds one value per study direction.
    fn tell_shaped(&self, ctx: TrialCtx<'_>, outcome: Outcome) -> Result<()> {
        let expected = self.config.directions().len();
        if outcome.len() == expected {
            return self.tell(ctx, outcome);
        }
        // A shape mismatch is the objective's mistake, so it fails that trial
        // rather than the study.
        let message = format!(
            "objective returned {} value(s) for a study with {expected} direction(s)",
            outcome.len()
        );
        self.fail_attempt(ctx, &message)
    }

    /// [`fail`](Study::fail)s the trial `ctx` runs, as its current attempt.
    fn fail_attempt(&self, ctx: TrialCtx<'_>, message: &str) -> Result<()> {
        let trial = ctx.meta().id;
        let attempt = ctx.attempt();
        self.fail(ctx, message, trial, attempt)
    }
}

/// Publishes cancellation as soon as a worker starts unwinding, without
/// inspecting shared state or waiting for the parent to join this thread.
#[cfg(feature = "system")]
struct StopOnWorkerUnwind<'stop_flag>(&'stop_flag AtomicBool);

#[cfg(feature = "system")]
impl Drop for StopOnWorkerUnwind<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::SeqCst);
        }
    }
}

#[cfg(all(test, feature = "system"))]
mod tests {
    use super::{BACKPRESSURE_MAX_SLEEP, BACKPRESSURE_YIELDS};
    use std::time::Duration;

    /// Backpressure retries yield first, then sleep for a doubling, capped
    /// interval, so a refused worker never spins a core indefinitely.
    #[test]
    fn backpressure_retries_yield_then_back_off_up_to_a_cap() {
        for retry in 0..BACKPRESSURE_YIELDS {
            assert_eq!(
                super::backpressure_backoff(retry),
                None,
                "retry {retry} yields"
            );
        }
        let sleeps: Vec<Duration> = (BACKPRESSURE_YIELDS..BACKPRESSURE_YIELDS + 12)
            .map(|retry| super::backpressure_backoff(retry).expect("later retries sleep"))
            .collect();
        assert_eq!(sleeps[0], Duration::from_micros(50));
        assert_eq!(sleeps[1], Duration::from_micros(100));
        assert!(sleeps.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(sleeps.last().copied(), Some(BACKPRESSURE_MAX_SLEEP));
        assert_eq!(
            super::backpressure_backoff(u32::MAX),
            Some(BACKPRESSURE_MAX_SLEEP)
        );
    }
}
