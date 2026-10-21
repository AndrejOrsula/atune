//! Typed study lifecycle events and observer adapters.
//!
//! Observers receive committed lifecycle changes. They are intentionally
//! synchronous and non-fallible: use them to enqueue lightweight notifications,
//! not to perform blocking I/O. A panicking observer is isolated from the study
//! state machine and reported through [`tracing`].

use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::telemetry::OperationId;
use crate::trial::TrialState;

/// A committed lifecycle event emitted by a [`Study`](super::Study).
///
/// The event carries identifiers and state only. Parameter values, objective
/// values, command arguments, storage paths, and checkpoint references are
/// deliberately excluded so telemetry cannot leak experiment data by default.
///
/// # Correlation
///
/// Every variant carries an [`OperationId`]. Events emitted by one unit of
/// lifecycle work — the `ask` that starts a trial and the `tell` that finishes
/// it, the start and the end of one `optimize` run — share one id, which is
/// what lets a consumer reassemble a trace from an interleaved stream. The id
/// is unique only *within a worker*, so the correlation key is the pair
/// `(worker, operation)`; see [`OperationId`] for why grouping by the
/// operation alone quietly produces wrong answers.
///
/// [`OperationId::NONE`] means this handle has no operation to attribute the
/// event to — a trial finalized by a handle that did not start it, for
/// instance. It is an honest gap, and consumers must treat it as "uncorrelated"
/// rather than as an operation in its own right.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StudyEvent {
    /// A new study was persisted and its runtime seams were initialized.
    StudyCreated {
        /// Storage-local study identity.
        study: StudyId,
        /// Identity of the handle that created it.
        worker: WorkerId,
        /// The `create` call this event belongs to.
        operation: OperationId,
    },
    /// An existing study was loaded and its runtime seams were restored.
    StudyLoaded {
        /// Storage-local study identity.
        study: StudyId,
        /// Identity of the handle that loaded it.
        worker: WorkerId,
        /// Trials already present when the handle was assembled.
        existing_trials: u64,
        /// The `load` call this event belongs to.
        operation: OperationId,
    },
    /// The growth rule took a decision for one side of one open parameter —
    /// a movement (`Crowding`, `VetoRolledBack`) or a brake, one variant for all seven
    /// [`GrowthReason`](crate::space::GrowthReason)s, so a live consumer can tell "not crowded" from
    /// "crowded and braked".
    ///
    /// Carries an **index, not a name, and no bounds**: this enum holds
    /// identifiers and state only (the privacy contract above), and a bound
    /// is unmistakably experiment data. `param` indexes the **name-sorted**
    /// parameter list of the widened space — the only ordering defined for
    /// both declared and define-by-run spaces — and each trial's own
    /// recorded `distributions` remain the authoritative range record.
    SpaceGrowthDecided {
        /// Storage-local study identity.
        study: StudyId,
        /// Index into the name-sorted parameter list of the widened space.
        param: u32,
        /// The side the decision concerns.
        side: crate::space::Side,
        /// What was decided.
        reason: crate::space::GrowthReason,
        /// The ask this decision was taken under.
        operation: OperationId,
    },
    /// An [`optimize`](super::Study::optimize) run started.
    OptimizationStarted {
        /// Storage-local study identity.
        study: StudyId,
        /// Identity of the driving handle.
        worker: WorkerId,
        /// Maximum evaluations this handle may run concurrently.
        parallelism: usize,
        /// The run this event belongs to; shared with its
        /// [`OptimizationFinished`](Self::OptimizationFinished).
        operation: OperationId,
    },
    /// An [`optimize`](super::Study::optimize) run returned.
    OptimizationFinished {
        /// Storage-local study identity.
        study: StudyId,
        /// Identity of the driving handle.
        worker: WorkerId,
        /// Whether the run returned `Ok`.
        succeeded: bool,
        /// The run this event belongs to; shared with its
        /// [`OptimizationStarted`](Self::OptimizationStarted).
        operation: OperationId,
    },
    /// A trial state transition committed successfully.
    TrialStateChanged {
        /// Storage-local study identity.
        study: StudyId,
        /// Storage-global trial identity.
        trial: TrialId,
        /// Per-study trial number used by deterministic sampling.
        number: TrialNumber,
        /// Identity of the handle that requested the transition.
        worker: WorkerId,
        /// State observed by the successful compare-and-swap.
        from: TrialState,
        /// Newly committed state.
        to: TrialState,
        /// The unit of work this transition belongs to: the start and the
        /// terminal transition of one in-flight trial share it.
        operation: OperationId,
    },
    /// A trial failed before a worker could take ownership of it.
    ///
    /// Storage keeps the trial in `Waiting` and records its error, preserving
    /// numbering while keeping it invisible to samplers.
    TrialAbandoned {
        /// Storage-local study identity.
        study: StudyId,
        /// Storage-global trial identity.
        trial: TrialId,
        /// Per-study trial number used by deterministic sampling.
        number: TrialNumber,
        /// Identity of the handle that abandoned the trial.
        worker: WorkerId,
        /// The `ask` whose failure abandoned the reservation.
        operation: OperationId,
    },
}

/// Receives typed study lifecycle events.
///
/// Implementations must return quickly and should not panic. Delivery is
/// synchronous with the operation that emits it. Parallel operations and
/// separate handles may invoke an observer concurrently. When panics unwind,
/// observer panics are caught, logged through `tracing`, and do not become study
/// errors; the observer stays registered and receives later events, so a
/// deterministic panic is logged once per event. With `panic = "abort"`, a
/// panic aborts the process.
///
/// Events can be delivered from inside the study's finalization, so an
/// observer must not block on a [`Study::optimize`](crate::study::Study::optimize)
/// of the same study (for example by joining the thread running it): that
/// loop's `ask` is refused with backpressure until delivery returns, and it
/// retries rather than fails, so neither ever finishes.
pub trait StudyObserver: Send + Sync {
    /// Handles one committed lifecycle event.
    fn on_event(&self, event: &StudyEvent);
}

impl<F> StudyObserver for F
where
    F: Fn(&StudyEvent) + Send + Sync,
{
    fn on_event(&self, event: &StudyEvent) {
        self(event);
    }
}

/// Observer adapter that emits [`StudyEvent`] values as structured `tracing`
/// events.
///
/// Libraries install no subscriber. Applications opt in by installing one;
/// without a subscriber this adapter is a no-op.
#[derive(Debug, Clone, Copy, Default)]
pub struct TracingObserver;

impl StudyObserver for TracingObserver {
    #[expect(
        clippy::too_many_lines,
        reason = "one structured-log arm per event variant; splitting would scatter the mapping"
    )]
    fn on_event(&self, event: &StudyEvent) {
        match *event {
            StudyEvent::StudyCreated {
                study,
                worker,
                operation,
            } => tracing::info!(
                target: "atune_core::study",
                study_id = study.get(),
                worker_id = worker.get(),
                operation = operation.get(),
                event = "study_created",
                "study created"
            ),
            StudyEvent::StudyLoaded {
                study,
                worker,
                existing_trials,
                operation,
            } => tracing::info!(
                target: "atune_core::study",
                study_id = study.get(),
                worker_id = worker.get(),
                existing_trials,
                operation = operation.get(),
                event = "study_loaded",
                "study loaded"
            ),
            StudyEvent::SpaceGrowthDecided {
                study,
                param,
                side,
                reason,
                operation,
            } => tracing::info!(
                target: "atune_core::study",
                study_id = study.get(),
                param_index = param,
                side = ?side,
                reason = ?reason,
                operation = operation.get(),
                event = "space_growth_decided",
                "space growth decided"
            ),
            StudyEvent::OptimizationStarted {
                study,
                worker,
                parallelism,
                operation,
            } => tracing::info!(
                target: "atune_core::study",
                study_id = study.get(),
                worker_id = worker.get(),
                parallelism,
                operation = operation.get(),
                event = "optimization_started",
                "optimization started"
            ),
            StudyEvent::OptimizationFinished {
                study,
                worker,
                succeeded,
                operation,
            } => tracing::info!(
                target: "atune_core::study",
                study_id = study.get(),
                worker_id = worker.get(),
                succeeded,
                operation = operation.get(),
                event = "optimization_finished",
                "optimization finished"
            ),
            StudyEvent::TrialStateChanged {
                study,
                trial,
                number,
                worker,
                from,
                to,
                operation,
            } => tracing::info!(
                target: "atune_core::study",
                study_id = study.get(),
                trial_id = trial.get(),
                trial_number = number.get(),
                worker_id = worker.get(),
                state_from = ?from,
                state_to = ?to,
                operation = operation.get(),
                event = "trial_state_changed",
                "trial state changed"
            ),
            StudyEvent::TrialAbandoned {
                study,
                trial,
                number,
                worker,
                operation,
            } => tracing::warn!(
                target: "atune_core::study",
                study_id = study.get(),
                trial_id = trial.get(),
                trial_number = number.get(),
                worker_id = worker.get(),
                operation = operation.get(),
                event = "trial_abandoned",
                "trial abandoned before start"
            ),
        }
    }
}

/// Emits through the built-in tracing adapter and then an injected observer.
pub(crate) fn emit(observer: Option<&dyn StudyObserver>, event: StudyEvent) {
    TracingObserver.on_event(&event);
    let Some(observer) = observer else {
        return;
    };
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer.on_event(&event))).is_err()
    {
        tracing::warn!(
            target: "atune_core::study",
            event = ?event,
            "study observer panicked; lifecycle continues"
        );
    }
}
