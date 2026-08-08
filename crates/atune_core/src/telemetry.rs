//! Operation correlation and bounded metrics.
//!
//! Two seams live here, and both exist so that observability can survive a
//! process boundary without this crate acquiring an opinion about where the
//! data goes.
//!
//! [`OperationId`] is the correlation key: one id is minted at an operation
//! boundary and carried by every [`StudyEvent`](crate::study::StudyEvent) that
//! operation emits, so a consumer can stitch a trial's
//! `Waiting -> Running -> Complete` story back together instead of guessing
//! from timestamps. It is a plain `u64` newtype and `Copy` because
//! [`StudyEvent`](crate::study::StudyEvent) is `Copy` and every emit site
//! depends on that.
//!
//! [`record`] is the metric hook: a closed [`Metric`] × [`Outcome`] pair, a
//! `u64` value and the operation it belongs to, emitted as one structured
//! `tracing` event on the [`METRICS_TARGET`] target.
//!
//! # No global state, no subscriber
//!
//! The only process-global thing in this module is the id counter. Nothing
//! here installs a `tracing` subscriber, allocates a buffer, or spawns a
//! thread — an *application* installs a subscriber and owns the exporter.
//! Without one, [`record`] is a disabled-callsite check and a return.

use core::sync::atomic::{AtomicU64, Ordering};
use serde::{Deserialize, Serialize};

/// The `tracing` target every [`record`] event is emitted on.
///
/// Stable: an exporter filters on this string, so changing it silently
/// disconnects every deployed exporter rather than failing a build.
pub const METRICS_TARGET: &str = "atune_core::metrics";

/// Hands out process-local operation ids, starting at 1.
///
/// Deliberately not seeded from a clock or a process id: `atune_core` stays
/// green on `wasm32-unknown-unknown` with `--no-default-features`, where
/// neither exists. Uniqueness across processes is the consumer's job — see the
/// invariants on [`OperationId`].
static NEXT_OPERATION: AtomicU64 = AtomicU64::new(1);

/// Correlates every event emitted by one logical operation.
///
/// An *operation* is one unit of lifecycle work a worker performs and can be
/// pointed at in a log: one `ask` that creates and starts a trial, one resume,
/// one finalization, one `optimize` run, one study open. Every event that unit
/// emits carries the same id, which is what turns a stream of independent
/// lifecycle records into a trace.
///
/// # Invariants
///
/// - **Unique within a worker, not globally.** Ids come from a process-local
///   counter that restarts at 1 every time the process does. Two workers — two
///   threads with different [`WorkerId`](crate::id::WorkerId)s, two processes,
///   the same process restarted — will each hand out `OperationId(1)`. The
///   correlation key a downstream consumer must use is therefore the **pair**
///   `(worker, operation)`. A dashboard that groups by `operation` alone
///   silently merges unrelated work from different workers, and it will look
///   plausible while doing it.
/// - [`NONE`](Self::NONE) is the reserved zero id and is never returned by
///   [`next`](Self::next). It means "this event belongs to no operation this
///   handle is tracking" — an honest gap, not a correlation.
/// - `Copy` and 8 bytes wide, because
///   [`StudyEvent`](crate::study::StudyEvent) is `Copy` and its emit sites
///   pass it by value.
///
/// ```
/// use atune_core::telemetry::OperationId;
///
/// let first = OperationId::next();
/// let second = OperationId::next();
/// assert_ne!(first, second);
/// assert!(!first.is_none());
/// assert!(OperationId::NONE.is_none());
/// ```
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct OperationId(u64);

impl OperationId {
    /// The absent operation: no operation is being tracked for this event.
    ///
    /// Reserved, never minted. An emit site that genuinely cannot know its
    /// operation — a trial finalized by a handle that did not start it, for
    /// instance — uses this rather than minting a fresh id, because a fresh id
    /// would claim a correlation that does not exist.
    pub const NONE: Self = Self(0);

    /// Mints the next process-local operation id.
    ///
    /// Call this once at an operation *boundary* and carry the result through
    /// to every event the operation emits. Minting per event defeats the whole
    /// purpose: the ids would be unique and correlate nothing.
    ///
    /// The counter wraps after 2^64 operations, which at a billion operations
    /// a second is roughly 584 years of continuous uptime; the wrapped zero is
    /// skipped so a wrapped counter can never masquerade as
    /// [`NONE`](Self::NONE).
    #[must_use]
    pub fn next() -> Self {
        let raw = NEXT_OPERATION.fetch_add(1, Ordering::Relaxed);
        Self(if raw == 0 {
            NEXT_OPERATION.fetch_add(1, Ordering::Relaxed)
        } else {
            raw
        })
    }

    /// Wraps a raw operation id — for a value that arrived over a wire.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw operation id, for putting on a wire or in a field.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Whether this is the reserved [`NONE`](Self::NONE) id.
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

impl core::fmt::Display for OperationId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "operation#{}", self.0)
    }
}

impl From<u64> for OperationId {
    fn from(raw: u64) -> Self {
        Self(raw)
    }
}

impl From<OperationId> for u64 {
    fn from(id: OperationId) -> Self {
        id.0
    }
}

/// What a recorded measurement measures.
///
/// Closed on purpose. A metric name is a label dimension in every exporter
/// that will consume these events, so the set of possible names must be
/// knowable by reading this file — an open `&str` metric name is how a
/// time-series database acquires a million dead series. Adding a variant is a
/// deliberate, reviewable edit; `#[non_exhaustive]` keeps that edit
/// non-breaking for out-of-tree matchers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Metric {
    /// How long a worker took to claim a trial it had reserved.
    ClaimLatency,
    /// One lease heartbeat renewal attempt.
    LeaseRenewal,
    /// One fail-over adjudication of a stale lease.
    FailoverOutcome,
    /// How far a durable outbox record is behind its terminal commit.
    OutboxLag,
    /// Connections a remote endpoint is currently serving.
    RemoteConnections,
    /// How long a remote request waited before it was served.
    RemoteQueueTime,
    /// How long a remote request took end to end.
    RemoteRequestLatency,
    /// One subprocess trial's execution result.
    SubprocessOutcome,
}

impl Metric {
    /// The stable wire name of this metric.
    ///
    /// Stable in the same sense as [`METRICS_TARGET`]: exporters and
    /// dashboards key on these strings, so a change here is a breaking change
    /// to somebody's alert, not a rename.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ClaimLatency => "claim_latency",
            Self::LeaseRenewal => "lease_renewal",
            Self::FailoverOutcome => "failover_outcome",
            Self::OutboxLag => "outbox_lag",
            Self::RemoteConnections => "remote_connections",
            Self::RemoteQueueTime => "remote_queue_time",
            Self::RemoteRequestLatency => "remote_request_latency",
            Self::SubprocessOutcome => "subprocess_outcome",
        }
    }
}

impl core::fmt::Display for Metric {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// How the measured operation ended.
///
/// Closed for the same reason [`Metric`] is: this is the second and last label
/// dimension an exporter may use. The set is deliberately coarse — it answers
/// "did it work, and if not, in which of the ways this system fails" and
/// nothing more. Detail belongs in the [`StudyEvent`](crate::study::StudyEvent)
/// stream or in an error, both of which are already bounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Outcome {
    /// The operation succeeded.
    Ok,
    /// The operation retried or waited because another worker held the target.
    Contended,
    /// The operation lost a race and gave the work up cleanly.
    Lost,
    /// The operation failed.
    Failed,
    /// The backend or peer does not implement the operation.
    Unsupported,
}

impl Outcome {
    /// The stable wire name of this outcome.
    ///
    /// Stable in the same sense as [`Metric::name`].
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Contended => "contended",
            Self::Lost => "lost",
            Self::Failed => "failed",
            Self::Unsupported => "unsupported",
        }
    }
}

impl core::fmt::Display for Outcome {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// Records one measurement as a structured `tracing` event.
///
/// The event is emitted on [`METRICS_TARGET`] at `DEBUG` — measurements are
/// high-frequency by nature and must not drown an operator's `INFO` stream —
/// with exactly four fields and no message:
///
/// | Field | Type | Role |
/// |---|---|---|
/// | `metric` | `&'static str` | [`Metric::name`] — label dimension |
/// | `outcome` | `&'static str` | [`Outcome::name`] — label dimension |
/// | `value` | `u64` | the measurement itself |
/// | `operation` | `u64` | [`OperationId::get`] — a per-event value |
///
/// # The cardinality contract
///
/// `metric` and `outcome` are closed sets and are **the only two fields an
/// exporter may use as label dimensions**. Their product is bounded by this
/// file and is small.
///
/// `operation` is a *value*, not a label. So is every identifier that may
/// appear alongside these events — study, trial, worker. Promoting any of them
/// to a label multiplies the series count by the number of trials a study runs,
/// which is unbounded and is exactly the failure this design exists to prevent.
/// Use `operation` to join a measurement back to a trace, never to slice a
/// time series.
///
/// # Privacy
///
/// A measurement is a count or a duration. Parameter values, objective values,
/// command arguments, environment values, storage specifications, checkpoint
/// references and paths never reach this function, and `value` must never be
/// used to smuggle one.
pub fn record(metric: Metric, outcome: Outcome, value: u64, operation: OperationId) {
    tracing::debug!(
        target: METRICS_TARGET,
        metric = metric.name(),
        outcome = outcome.name(),
        value,
        operation = operation.get(),
    );
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests may panic and unwrap to assert an exact field set"
)]
mod tests {
    //! The metric contract is a *string* contract: names and the field set are
    //! what an exporter binds to, so they are pinned here and a change to one
    //! is a visible, deliberate edit rather than a silent break.

    use super::{METRICS_TARGET, Metric, OperationId, Outcome, record};
    use std::sync::{Arc, Mutex};

    /// Collects the field names of every event on [`METRICS_TARGET`].
    #[derive(Debug, Default)]
    struct CapturedEvent {
        /// Field names in emission order.
        fields: Vec<String>,
        /// `Debug`-rendered field values, parallel to `fields`.
        values: Vec<String>,
    }

    impl tracing::field::Visit for CapturedEvent {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn core::fmt::Debug) {
            self.fields.push(field.name().to_owned());
            self.values.push(format!("{value:?}"));
        }

        // An exporter reads a label as the bare string, not as its `Debug`
        // rendering; capturing it the same way keeps the assertion honest.
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.fields.push(field.name().to_owned());
            self.values.push(value.to_owned());
        }
    }

    /// A subscriber that keeps every metric event and ignores everything else.
    #[derive(Debug, Default)]
    struct Capture {
        /// Events seen on the metrics target, in order.
        events: Arc<Mutex<Vec<CapturedEvent>>>,
    }

    impl tracing::Subscriber for Capture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == METRICS_TARGET
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut captured = CapturedEvent::default();
            event.record(&mut captured);
            self.events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(captured);
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    #[test]
    fn a_metric_event_carries_exactly_the_four_contracted_fields() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let subscriber = Capture {
            events: Arc::clone(&events),
        };
        tracing::subscriber::with_default(subscriber, || {
            record(
                Metric::ClaimLatency,
                Outcome::Contended,
                17,
                OperationId::new(9),
            );
        });

        let events = events.lock().unwrap();
        assert_eq!(events.len(), 1, "one call records exactly one event");
        assert_eq!(
            events[0].fields,
            ["metric", "outcome", "value", "operation"],
            "the metric field set is the exporter's contract and is fixed"
        );
        assert_eq!(
            events[0].values,
            ["claim_latency", "contended", "17", "9"],
            "names are rendered, ids and values are rendered raw"
        );
    }

    #[test]
    fn every_metric_name_is_a_stable_snake_case_string() {
        assert_eq!(Metric::ClaimLatency.name(), "claim_latency");
        assert_eq!(Metric::LeaseRenewal.name(), "lease_renewal");
        assert_eq!(Metric::FailoverOutcome.name(), "failover_outcome");
        assert_eq!(Metric::OutboxLag.name(), "outbox_lag");
        assert_eq!(Metric::RemoteConnections.name(), "remote_connections");
        assert_eq!(Metric::RemoteQueueTime.name(), "remote_queue_time");
        assert_eq!(
            Metric::RemoteRequestLatency.name(),
            "remote_request_latency"
        );
        assert_eq!(Metric::SubprocessOutcome.name(), "subprocess_outcome");
    }

    #[test]
    fn every_outcome_name_is_a_stable_snake_case_string() {
        assert_eq!(Outcome::Ok.name(), "ok");
        assert_eq!(Outcome::Contended.name(), "contended");
        assert_eq!(Outcome::Lost.name(), "lost");
        assert_eq!(Outcome::Failed.name(), "failed");
        assert_eq!(Outcome::Unsupported.name(), "unsupported");
    }

    #[test]
    fn recording_a_metric_without_a_subscriber_does_nothing_observable() {
        // The library installs no subscriber, so this is the shape every
        // embedding sees until it opts in: a callsite check and a return.
        record(Metric::OutboxLag, Outcome::Ok, 0, OperationId::NONE);
        record(
            Metric::LeaseRenewal,
            Outcome::Failed,
            u64::MAX,
            OperationId::next(),
        );
    }

    #[test]
    fn minted_operation_ids_are_distinct_and_never_the_reserved_none() {
        let ids: Vec<OperationId> = (0..64).map(|_| OperationId::next()).collect();
        for id in &ids {
            assert!(!id.is_none(), "next() never hands out the reserved zero");
        }
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len(), "minted ids are distinct");
    }

    #[test]
    fn the_reserved_none_id_round_trips_as_zero() {
        assert_eq!(OperationId::NONE.get(), 0);
        assert_eq!(OperationId::default(), OperationId::NONE);
        assert_eq!(OperationId::new(7).get(), 7);
        assert_eq!(u64::from(OperationId::from(7_u64)), 7);
        assert_eq!(OperationId::new(7).to_string(), "operation#7");
    }

    #[test]
    fn an_operation_id_serializes_as_its_bare_number() {
        let json = serde_json::to_string(&OperationId::new(42)).expect("serialize");
        assert_eq!(json, "42");
        let back: OperationId = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, OperationId::new(42));
    }
}
