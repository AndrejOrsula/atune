use super::{
    Assignment, Error, PendingReplacement, Queued, REPLACEMENT_STATE, RETRY_STATE,
    ReplacementRecord, ReplacementSpec, Result, RetryRecord, StartTrial, Study, TerminalOutcome,
    TrialCtx, TrialId, TrialReservation, TrialState, TrialTemplate, is_scalar_mutation,
};

impl Study {
    /// What a trial records about being a retry, if it is one.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn retry_record(&self, trial: TrialId) -> Result<Option<RetryRecord>> {
        if let Some(record) =
            REPLACEMENT_STATE.read::<ReplacementRecord>(self.storage.as_ref(), self.id, trial)?
        {
            return Ok(record.retry_of.map(|retry_of| RetryRecord {
                attempt: record.attempt,
                retry_of,
            }));
        }
        RETRY_STATE.read(self.storage.as_ref(), self.id, trial)
    }

    /// Queues a trial to be created with something already decided.
    ///
    /// The enqueued parameters outrank every sampler: they are step 2 of the
    /// priority chain documented on [`TrialCtx`]. Templates are consumed in
    /// FIFO order by [`ask`](Study::ask); once the queue is empty, trials are
    /// sampled normally again. An `ask` that takes a template but then fails
    /// before the trial is running puts it back at the **front** of the queue,
    /// so an explicitly requested configuration is never lost.
    ///
    /// # Determinism: an enqueued study is replayable, not pre-determined
    ///
    /// [Trial-number-indexed
    /// determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
    /// holds for a stateless sampler **with an empty template
    /// queue**. Enqueuing makes the number-to-template mapping order-dependent:
    /// which trial number a template lands on is decided by which
    /// [`ask`](Study::ask) claims it, and under
    /// [`parallelism(n)`](crate::study::StudyBuilder::parallelism) with `n > 1`
    /// that is
    /// thread scheduling. The *values* a template fixes are of course exactly
    /// what was enqueued; it is the pairing with a trial number that floats.
    /// Such a study is **replayable** (its history explains itself) rather than
    /// **pre-determined** (computable from the seed before it runs).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the internal queue lock is poisoned.
    pub fn enqueue(&self, template: TrialTemplate) -> Result<()> {
        self.lock_queue()?.push_back((template, 0, None));
        Ok(())
    }

    /// Records a failure and re-enqueues the configuration if it may retry.
    ///
    /// The re-enqueue happens when the failure is *observed*, which under
    /// parallelism is thread-scheduling dependent — the caveat
    /// [`RetryPolicy`] documents. It is not fixable by locking here: the
    /// ordering is in the observation, not in the queue.
    pub(super) fn fail(
        &self,
        mut ctx: TrialCtx<'_>,
        message: &str,
        trial: TrialId,
        attempt: u32,
    ) -> Result<()> {
        let retry = (attempt < self.retry.max_retries).then_some((trial, attempt + 1));
        self.terminal_ctx(&mut ctx, TerminalOutcome::Failed(message.to_owned()), retry)
    }

    /// Adds a still-waiting durable replacement once per handle.
    pub(super) fn queue_replacement(
        &self,
        reservation: TrialReservation,
        spec: &ReplacementSpec,
    ) -> Result<()> {
        if self.storage.get_trial(reservation.trial_id())?.state != TrialState::Waiting {
            return Ok(());
        }
        let pending = PendingReplacement {
            reservation,
            attempt: spec.attempt,
            retry_of: spec.retry_of,
        };
        let mut queue = self.lock_replacements()?;
        if !queue.iter().any(|queued| queued.reservation == reservation) {
            queue.push_back(pending);
        }
        Ok(())
    }

    /// Builds a fork child's template: the parent's parameters with `mutation`
    /// applied, and the parent recorded as lineage.
    ///
    /// The child's `fixed` parameters are the parent's params overridden by the
    /// mutation, so the child reproduces the parent's configuration and only the
    /// perturbed dimensions differ (PBT exploit-and-explore). The parent
    /// reference rides [`TrialTemplate::parent`] into
    /// [`FrozenTrial::parent`](crate::trial::FrozenTrial::parent).
    ///
    /// # Scalar mutations only
    ///
    /// A fork child resumes from the parent's checkpoint, so a mutation may only
    /// perturb **scalar** (numeric) hyperparameters — a learning rate, a clip
    /// range. A categorical or boolean mutation changes the *shape* of the
    /// model (its architecture, which components exist), and the parent
    /// checkpoint would not load into it; such
    /// a mutation is refused with [`Error::InvalidSpace`] rather than producing
    /// a child that cannot start.
    pub(super) fn build_fork_template(
        &self,
        parent: TrialId,
        mutation: &Assignment,
    ) -> Result<TrialTemplate> {
        for (name, value) in mutation {
            if !is_scalar_mutation(value) {
                return Err(Error::InvalidSpace(format!(
                    "fork mutation for `{name}` is {value:?}, which is not a scalar: a fork may \
                     only perturb continuous hyperparameters — a shape (categorical/boolean) \
                     parameter is resume-blocked because the parent checkpoint would not load \
                     (https://andrejorsula.github.io/atune/latest/howto/population-based-training/)"
                )));
            }
        }
        let mut params = self.storage.get_trial(parent)?.params;
        for (name, value) in mutation {
            params.insert(name.clone(), *value);
        }
        Ok(TrialTemplate::fork(parent, params))
    }

    /// Claims the next durable retry/fork reservation reconstructed from an
    /// outbox. A lost claim is benign: another worker already owns or retired
    /// that record, so this handle continues with the next one.
    pub(super) fn try_replacement(&self, now: u64) -> Result<Option<TrialCtx<'_>>> {
        loop {
            let Some(pending) = self.lock_replacements()?.pop_front() else {
                return Ok(None);
            };
            let view = match self.view() {
                Ok(view) => view,
                Err(error) => {
                    self.restore_replacement(pending);
                    return Err(error);
                }
            };
            match self.start_trial(view, None, Some(pending), now) {
                Ok(StartTrial::Started(ctx)) => return Ok(Some(ctx)),
                Ok(StartTrial::ReplacementUnavailable) => {}
                Ok(StartTrial::BudgetExhausted) => {
                    self.restore_replacement(pending);
                    return Ok(None);
                }
                Err(error) => {
                    self.restore_replacement(pending);
                    return Err(error);
                }
            }
        }
    }

    /// The next queued template, if any, with its attempt number.
    pub(super) fn next_template(&self) -> Result<Option<Queued>> {
        Ok(self.lock_queue()?.pop_front())
    }

    /// Returns a template that was taken but never spent.
    ///
    /// It goes to the **front**, because it was the front: an `ask` that failed
    /// must not reorder what the user enqueued. Best effort by design — the
    /// caller is already returning the real error, and a poisoned queue lock
    /// must not replace it. (Under `parallelism > 1` a restore can still land
    /// behind a template another worker took in the meantime; the queue is
    /// order-dependent under parallelism anyway, which is exactly what
    /// [`enqueue`](Study::enqueue) documents.)
    pub(super) fn restore_template(&self, queued: Queued) {
        if let Ok(mut queue) = self.queue.lock() {
            queue.push_front(queued);
        }
    }

    /// Restores an unclaimed durable replacement to the front of its queue.
    pub(super) fn restore_replacement(&self, pending: PendingReplacement) {
        if let Ok(mut queue) = self.replacements.lock() {
            queue.push_front(pending);
        }
    }
}
