//! The crate-wide error type.
//!
//! `atune` reports library failures through [`Result`]. User-provided Rust
//! objectives and callbacks may unwind through library calls. Every failure
//! mode that a caller might reasonably want to
//! *distinguish* gets its own variant rather than being flattened into a
//! string.
//!
//! Two variants carry special meaning:
//!
//! - [`Error::TrialPruned`] is a **sentinel**, not a failure. It is what
//!   [`TrialCtx::should_stop`](crate::objective::TrialCtx::should_stop)
//!   returns so that objective code can bail out with `?` when a scheduler
//!   decides the trial is not worth continuing. A trial that ends this way is
//!   recorded as [`TrialState::Pruned`](crate::trial::TrialState::Pruned), not
//!   as a failure.
//! - [`Error::LostRace`] is the *typed* form of "somebody else got there
//!   first". Storage backends report a lost state transition as `Ok(false)`
//!   from [`Storage::try_transition`](crate::storage::Storage::try_transition);
//!   this variant exists for the paths where the loss is not expressible as a
//!   boolean.
use core::{error, result};

// Library failures use the `Result` alias; the immutable-finished-trial rule
// is documented in `docs/concepts/storage.md`.

/// The crate-wide result alias.
pub type Result<T> = result::Result<T, Error>;

/// Everything that can go wrong inside `atune`.
///
/// The type is fully owned (no borrowed lifetimes) and `Send + Sync`, so it
/// can cross thread and process boundaries, be stored in a trial record, and
/// be boxed into a foreign error chain.
#[derive(Debug, thiserror::Error)]
#[must_use]
#[non_exhaustive]
pub enum Error {
    /// The trial was pruned by the scheduler; the objective should stop.
    ///
    /// This is the `?`-able sentinel described in the module documentation. It
    /// signals a *decision*, not an error: the trial's last intermediate value
    /// becomes its objective value
    /// (see [`FrozenTrial::objective_value`](crate::trial::FrozenTrial::objective_value)).
    #[error("trial pruned")]
    TrialPruned,

    /// The trial was paused by the scheduler; the objective should stop, but
    /// the trial is **not finished** and may be resumed later.
    ///
    /// The `?`-able sibling of [`TrialPruned`](Error::TrialPruned), returned by
    /// [`TrialCtx::report`](crate::objective::TrialCtx::report) /
    /// [`TrialCtx::should_stop`](crate::objective::TrialCtx::should_stop) when a
    /// scheduler answers [`Decision::Pause`](crate::scheduler::Decision::Pause).
    /// A trial that ends its evaluation this way is recorded as
    /// [`TrialState::Paused`](crate::trial::TrialState::Paused) — it keeps its
    /// checkpoint reference and can be woken again with
    /// [`Command::ResumeTrial`](crate::scheduler::Command::ResumeTrial) — rather
    /// than as a failure or a terminal prune.
    #[error("trial paused")]
    TrialPaused,

    /// A parameter's distribution is incompatible with the one already
    /// recorded for that name in this study, or persisted data cannot be
    /// adopted by the code reading it.
    ///
    /// For distributions, numeric bound drift is *accepted*; a change of
    /// categorical choice set, of log scaling, or of distribution kind is
    /// rejected — see
    /// [`Distribution::is_compatible_with`](crate::space::Distribution::is_compatible_with).
    ///
    /// For persisted state, `param` names the state (for example
    /// `sampler state`) rather than a parameter. A restore or replacement
    /// refuses a blob of another kind or of a schema version the reader does
    /// not migrate — see
    /// [`StateBlob::ensure_schema`](crate::storage::StateBlob::ensure_schema) —
    /// and leaves the stored data untouched.
    #[error("`{param}` is incompatible with the recorded data: {reason}")]
    Incompatible {
        /// The parameter name, or the persisted state's name.
        param: String,
        /// Why the two distributions cannot describe the same parameter, or
        /// why the persisted data cannot be adopted.
        reason: String,
    },

    /// A parameter name was referenced that the search space does not declare.
    #[error("unknown parameter `{0}`")]
    UnknownParam(String),

    /// A value falls outside the support of its distribution.
    #[error("value for parameter `{param}` is out of range: {detail}")]
    OutOfRange {
        /// The parameter name.
        param: String,
        /// What was expected and what was seen.
        detail: String,
    },

    /// A search space (or a single distribution) is malformed.
    ///
    /// Raised by the fallible [`Distribution`](crate::space::Distribution)
    /// constructors: `low > high`, a non-finite bound, a non-positive step, a
    /// logarithmic distribution whose lower bound is not strictly positive, a
    /// duplicate parameter name, an empty or duplicated categorical choice
    /// set.
    #[error("invalid search space: {0}")]
    InvalidSpace(String),

    /// A finite search space has no unvisited configuration left.
    ///
    /// Returned by exhaustive samplers (`Grid`) once every point of the
    /// cartesian product has been handed out.
    #[error("search space exhausted")]
    SpaceExhausted,

    /// A concurrent worker won a race for the same resource.
    ///
    /// Callers should re-read state and retry rather than fail the study.
    #[error("lost a race against a concurrent worker")]
    LostRace,

    /// Capacity is occupied or another active owner must finish first.
    ///
    /// This is deliberately *not* silence: the alternative — dropping the
    /// oldest entry to make room — loses the record that lets a finished trial
    /// be matched back to the work that produced it, and a search that has
    /// quietly stopped learning looks exactly like one that is working.
    /// Recovery also reports this when a read-back confirms that a different
    /// held finalization claim won an acquisition race. Retrying after the
    /// outstanding work drains or the active owner finishes is the intended
    /// response; recovery itself does not retry a failed acquisition.
    #[error("backpressure: {0}")]
    Backpressure(String),

    /// A bounded resource cannot fit the requested operation.
    ///
    /// This is distinct from [`Backpressure`](Error::Backpressure): the
    /// operation is too large for its configured bound even when no other
    /// caller is contending for capacity.
    #[error("resource limit for {resource}: {limit}")]
    ResourceLimit {
        /// The bounded resource that rejected the operation.
        resource: String,
        /// The configured finite limit.
        limit: usize,
    },

    /// The selected backend does not provide the requested atomic capability.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// An ownership-fenced operation was attempted with a stale owner/epoch
    /// token or stale lease observation.
    #[error("trial lease lost")]
    LeaseLost,

    /// A mutation was submitted, but whether it committed is unknown.
    ///
    /// The call failed where the change may or may not have become durable:
    /// `SQLite` reported an error from an atomic import's `COMMIT`, a remote
    /// lifecycle mutation lost its response and the reconnect reached a
    /// restarted server, whose replay ledger is gone, or a journal head
    /// publication's rename reported the staged file missing while this
    /// writer still held its lock and the result could not be verified
    /// against the canonical journal. Do not retry blindly with a fresh
    /// operation id, which can apply the change twice. Replay the same
    /// operation id where the backend still offers it, or observe the durable
    /// state first and resubmit only what is missing.
    ///
    /// [`is_retryable`](Error::is_retryable) is `false` for this variant.
    #[error("outcome uncertain: {0}")]
    OutcomeUncertain(String),

    /// The requested operation contradicts durable state.
    ///
    /// The canonical case is mutating a finished trial: `Complete`, `Pruned`
    /// and `Failed` trials are immutable — see [the states a trial moves
    /// through](https://andrejorsula.github.io/atune/latest/concepts/study-and-trial/).
    #[error("conflict: {0}")]
    Conflict(String),

    /// The requested study, trial or state blob does not exist.
    #[error("not found: {0}")]
    NotFound(String),

    /// A storage backend failed for a backend-specific reason.
    #[error("storage: {0}")]
    Storage(String),

    /// A trial's fork provenance is missing or inconsistent, so its lineage
    /// cannot be exported as a recipe
    /// ([`Study::recipe`](crate::study::Study::recipe)).
    ///
    /// Raised when a trial on the path names a parent the study does not
    /// contain, or is a fork without its `atune.lineage` record. Nothing
    /// is inferred from reports in its place.
    #[error("trial {trial}: {reason}")]
    Lineage {
        /// The per-study number of the trial whose provenance is incomplete.
        trial: u64,
        /// What is missing.
        reason: String,
    },

    /// A sampler failed to produce a value.
    #[error("sampler: {0}")]
    Sampler(String),

    /// A scheduler failed to reach a decision.
    #[error("scheduler: {0}")]
    Scheduler(String),

    /// The user's objective function failed.
    ///
    /// The original error is preserved as the source of the chain so that a
    /// failed trial's record keeps the real cause.
    #[error("objective failed: {0}")]
    Objective(#[source] Box<dyn error::Error + Send + Sync>),
}

impl Error {
    /// Wraps a user error from an objective function.
    ///
    /// ```
    /// use atune_core::error::Error;
    ///
    /// let io = std::io::Error::other("checkpoint missing");
    /// let err = Error::objective(io);
    /// assert!(matches!(err, Error::Objective(_)));
    /// ```
    pub fn objective<E>(source: E) -> Self
    where
        E: error::Error + Send + Sync + 'static,
    {
        Self::Objective(Box::new(source))
    }

    /// Returns `true` for the [`Error::TrialPruned`] sentinel.
    ///
    /// Study loops use this to route a pruned trial to
    /// [`TrialState::Pruned`](crate::trial::TrialState::Pruned) instead of
    /// [`TrialState::Failed`](crate::trial::TrialState::Failed).
    #[must_use]
    pub const fn is_pruned(&self) -> bool {
        matches!(self, Self::TrialPruned)
    }

    /// Returns `true` for the [`Error::TrialPaused`] sentinel.
    ///
    /// Study loops use this to route a paused trial to
    /// [`TrialState::Paused`](crate::trial::TrialState::Paused) — a resumable,
    /// non-terminal state — instead of
    /// [`TrialState::Failed`](crate::trial::TrialState::Failed).
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        matches!(self, Self::TrialPaused)
    }

    /// Returns `true` if retrying the operation may succeed.
    ///
    /// Lost races and stale lease observations can be transient. This is a retry
    /// hint, not a guarantee that replaying an arbitrary operation is safe.
    /// [`Error::OutcomeUncertain`] is never retryable: the failed mutation may
    /// already have committed. `Study::optimize` uses it when `ask` fails before
    /// the objective runs; failed-trial retries are a study-level concern.
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(self, Self::LostRace | Self::LeaseLost)
    }
}

#[cfg(test)]
mod tests {
    use super::{Error, Result};
    use core::error;
    use std::io;

    const fn assert_send_sync<T: Send + Sync + 'static>() {}

    #[test]
    fn error_is_send_sync_and_owned() {
        assert_send_sync::<Error>();
        assert_send_sync::<Result<()>>();
    }

    #[test]
    fn pruned_sentinel_is_distinguishable() {
        assert!(Error::TrialPruned.is_pruned());
        assert!(!Error::LostRace.is_pruned());
        assert!(Error::LostRace.is_retryable());
        assert!(Error::LeaseLost.is_retryable());
        assert!(!Error::TrialPruned.is_retryable());
    }

    #[test]
    fn paused_sentinel_is_distinguishable() {
        assert!(Error::TrialPaused.is_paused());
        assert!(!Error::TrialPaused.is_pruned(), "pause is not a prune");
        assert!(!Error::TrialPruned.is_paused(), "prune is not a pause");
        assert!(!Error::TrialPaused.is_retryable());
        assert_eq!(Error::TrialPaused.to_string(), "trial paused");
    }

    #[test]
    fn outcome_uncertain_is_typed_and_never_retryable() {
        let err = Error::OutcomeUncertain("commit reported an I/O error".into());
        assert!(
            !err.is_retryable(),
            "a mutation that may have committed must not be retried blindly"
        );
        assert!(!err.is_pruned());
        assert!(!err.is_paused());
        assert_eq!(
            err.to_string(),
            "outcome uncertain: commit reported an I/O error"
        );
    }

    #[test]
    fn objective_wraps_a_source() {
        let err = Error::objective(io::Error::other("boom"));
        let source = error::Error::source(&err).map(ToString::to_string);
        assert_eq!(source.as_deref(), Some("boom"));
        assert_eq!(err.to_string(), "objective failed: boom");
    }

    #[test]
    fn messages_name_the_parameter() {
        let err = Error::Incompatible {
            param: "lr".into(),
            reason: "choice set changed".into(),
        };
        assert!(err.to_string().contains("lr"));
        assert!(err.to_string().contains("choice set changed"));
    }
}
