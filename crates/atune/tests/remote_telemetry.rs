//! The remote client's metric call sites, captured.
//!
//! `atune_core`'s own tests pin the *shape* of a metric event — its names and
//! its field set. What they cannot show is that anything ever emits one, or
//! that the two halves of a call can be joined back together, which is the
//! only reason the operation id is on the event at all. That is what this
//! file checks, over a real socket.
#![cfg(feature = "remote")]

use atune::remote;
use atune::remote::{RemoteStorage, ServeConfig};
use atune_core::error;
use atune_core::pareto::constraint;
use atune_core::storage::{Cursor, MemStorage, ReserveAndCreateRequest, Storage};
use atune_core::study::{StudyConfig, StudyReader};
use atune_core::telemetry::{METRICS_TARGET, Metric};
use core::fmt::Debug;
use std::collections::BTreeMap;
use std::net::TcpListener;
use std::sync::{Arc, Mutex, Once};
use std::thread;
use std::time::Duration;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Record};
use tracing::{Subscriber, span, subscriber};

/// One captured metric event, as an exporter would see it: two label strings,
/// a value, and the operation it belongs to.
#[derive(Debug, Default, Clone)]
struct Event {
    fields: BTreeMap<String, String>,
}

impl Event {
    fn get(&self, name: &str) -> &str {
        self.fields.get(name).map_or("", String::as_str)
    }
}

impl Visit for Event {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }
}

/// Keeps every event on the metrics target and ignores the rest.
#[derive(Debug, Default, Clone)]
struct Capture {
    events: Arc<Mutex<Vec<Event>>>,
}

impl Capture {
    fn events(&self) -> Result<Vec<Event>, &'static str> {
        self.events
            .lock()
            .map(|events| events.clone())
            .map_err(|_| "the test event capture mutex is poisoned")
    }
}

impl Subscriber for Capture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == METRICS_TARGET || metadata.target() == "atune::remote"
    }

    fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }

    fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut captured = Event::default();
        event.record(&mut captured);
        // Subscriber callbacks cannot return poison errors; the tests surface
        // this skipped capture through the fallible `events` accessor.
        if let Ok(mut events) = self.events.lock() {
            events.push(captured);
        }
    }

    fn enter(&self, _span: &span::Id) {}

    fn exit(&self, _span: &span::Id) {}
}

/// Raises the process-global `tracing` state once, so a *scoped* subscriber can
/// be heard at all.
///
/// `tracing`'s macros consult the global max-level filter and the cached
/// per-callsite `Interest` before they consult any subscriber, and both are
/// derived from the **global** default — which, with only `with_default` in
/// play, is `NoSubscriber`. A permissive global default installed once puts
/// those two gates in a state where the scoped subscribers below are actually
/// asked.
///
/// Without it the first scoped capture in a fresh process sees nothing:
/// `a_remote_call_emits_a_joinable_queue_time_and_latency` failed **10 runs out
/// of 10** under `--test-threads=1`, where it is the one that runs first, and
/// about 1 in 10 with the default thread count, where its sibling sometimes
/// warms the gates first. The claim was never wrong — the events are emitted —
/// but nothing could hear them.
///
/// The same fix, for the same mechanism, as `atune_core`'s
/// `telemetry::tests::open_global_gates` (first measured in `study::handle`), which measured 0
/// failures in 80 after it. This file is the copy that missed it; the two
/// cannot share one helper, because they are different binaries.
///
/// A permissive default changes nothing either test asserts: it answers `true`
/// and discards, so the "no subscriber installed" half below still runs with no
/// *capturing* subscriber, and now genuinely emits rather than being filtered
/// out before it can — which is the stronger version of that equivalence claim.
fn open_the_global_gates() {
    struct Permissive;
    impl Subscriber for Permissive {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }
        fn record(&self, _span: &span::Id, _values: &Record<'_>) {}
        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}
        fn event(&self, _event: &tracing::Event<'_>) {}
        fn enter(&self, _span: &span::Id) {}
        fn exit(&self, _span: &span::Id) {}
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // Err means the other test won the race and set one first, which is
        // just as good: what matters is that *a* global default exists.
        let _ = subscriber::set_global_default(Permissive);
    });
}

/// Every remote call emits its queue time and its latency, and the two carry
/// the same operation id so an operator can tell "waiting for the handle" from
/// "waiting for the server" *for one call* rather than in aggregate.
#[test]
fn a_remote_call_emits_a_joinable_queue_time_and_latency() -> Result<(), &'static str> {
    open_the_global_gates();
    let capture = Capture::default();
    let seen = capture.clone();

    subscriber::with_default(capture, || {
        let remote = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new()))
            .expect("the embedded server must start");
        let study = remote
            .create_study(StudyConfig::new("telemetry"))
            .expect("create_study must succeed");
        let trial = remote.create_trial(study, None).expect("create_trial");
        remote.get_trial(trial.id).expect("get_trial");
    });

    let events = seen.events()?;
    assert!(!events.is_empty(), "no metric event reached the subscriber");

    let queue: Vec<&Event> = events
        .iter()
        .filter(|e| e.get("metric") == Metric::RemoteQueueTime.name())
        .collect();
    let latency: Vec<&Event> = events
        .iter()
        .filter(|e| e.get("metric") == Metric::RemoteRequestLatency.name())
        .collect();

    assert!(
        queue.len() >= 3 && latency.len() == queue.len(),
        "every call must emit exactly one of each: {} queue, {} latency",
        queue.len(),
        latency.len()
    );

    // The join: the ids pair up one for one, and none of them is the null id —
    // a metric that always says `operation=0` looks joinable and is not.
    let queue_ids: Vec<&str> = queue.iter().map(|e| e.get("operation")).collect();
    let latency_ids: Vec<&str> = latency.iter().map(|e| e.get("operation")).collect();
    assert_eq!(queue_ids, latency_ids, "the two halves must share an id");
    assert!(
        queue_ids.iter().all(|id| *id != "0"),
        "a call's measurements must carry a real operation id: {queue_ids:?}"
    );
    let mut unique = queue_ids.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(
        unique.len(),
        queue_ids.len(),
        "two different calls must not share one id: {queue_ids:?}"
    );

    // The cardinality contract, at a real call site: two closed labels, a
    // value, and the id — nothing per-trial or per-study smuggled alongside.
    for event in queue.iter().chain(&latency) {
        let mut names: Vec<&str> = event.fields.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            vec!["metric", "operation", "outcome", "value"],
            "unexpected field set on a metric event"
        );
        assert_eq!(event.get("outcome"), "ok");
    }
    Ok(())
}

/// Lifecycle calls use the lazy control connection, but keep the same closed
/// metric contract and one correlation value for queue plus end-to-end time.
#[test]
fn a_lifecycle_control_call_emits_joinable_remote_metrics() -> Result<(), &'static str> {
    open_the_global_gates();
    let capture = Capture::default();
    let seen = capture.clone();

    subscriber::with_default(capture, || -> Result<(), &'static str> {
        let remote = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
        let study = remote
            .create_study(StudyConfig::new("lifecycle-telemetry"))
            .unwrap();
        let before = seen.events()?.len();
        remote
            .trial_lifecycle()
            .unwrap()
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
            .unwrap();
        let events = seen.events()?;
        let lifecycle_events = &events[before..];
        let queue: Vec<&Event> = lifecycle_events
            .iter()
            .filter(|event| event.get("metric") == Metric::RemoteQueueTime.name())
            .collect();
        let latency: Vec<&Event> = lifecycle_events
            .iter()
            .filter(|event| event.get("metric") == Metric::RemoteRequestLatency.name())
            .collect();
        let [queue_metric] = queue.as_slice() else {
            panic!("one lifecycle call has one queue metric");
        };
        let [latency_metric] = latency.as_slice() else {
            panic!("one lifecycle call has one latency metric");
        };
        assert_eq!(
            queue_metric.get("operation"),
            latency_metric.get("operation")
        );
        assert_ne!(queue_metric.get("operation"), "0");
        assert_eq!(queue_metric.get("outcome"), "ok");
        assert_eq!(latency[0].get("outcome"), "ok");
        for event in queue.iter().chain(&latency) {
            let mut names: Vec<&str> = event.fields.keys().map(String::as_str).collect();
            names.sort_unstable();
            assert_eq!(
                names,
                vec!["metric", "operation", "outcome", "value"],
                "lifecycle metrics must not carry payload or identifier labels"
            );
        }
        Ok(())
    })?;
    Ok(())
}

/// A remote observer hydrates through the same canonical snapshot seam as an
/// in-process reader. The structural metrics therefore retain their exact
/// closed names and counts across the transport rather than being replaced by
/// a remote-specific approximation.
#[test]
fn a_remote_snapshot_keeps_structural_metric_parity() -> Result<(), &'static str> {
    open_the_global_gates();
    let capture = Capture::default();
    let seen = capture.clone();

    subscriber::with_default(capture, || {
        let backend = Arc::new(MemStorage::new());
        let study = backend
            .create_study(StudyConfig::new("remote-snapshot-telemetry"))
            .unwrap();
        backend.create_trial(study, None).unwrap();
        backend.create_trial(study, None).unwrap();
        let remote = Arc::new(RemoteStorage::try_new_embedded(backend).unwrap());
        StudyReader::try_new(remote, study).unwrap();
    });

    let events = seen.events()?;
    let structural: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|event| {
            let metric = event.get("metric");
            matches!(
                metric,
                "snapshot_trials" | "snapshot_state_entries" | "snapshot_pending_outbox"
            )
            .then_some((metric, event.get("value")))
        })
        .collect();
    assert_eq!(
        structural,
        vec![
            (Metric::SnapshotTrials.name(), "2"),
            (Metric::SnapshotStateEntries.name(), "0"),
            (Metric::SnapshotPendingOutbox.name(), "0"),
        ]
    );
    Ok(())
}

/// A snapshot larger than one wire page still emits one exact structural
/// count for every hydrated component. State and a pending outbox are placed
/// after the trial-page boundary so the server must carry them through the
/// continuation page rather than dropping or double-counting them.
#[test]
fn a_remote_multi_page_snapshot_counts_trials_state_and_pending_outbox_exactly()
-> Result<(), &'static str> {
    open_the_global_gates();
    let capture = Capture::default();
    let seen = capture.clone();

    subscriber::with_default(capture, || {
        use atune_core::id::WorkerId;
        use atune_core::pareto::constraint::{CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION};
        use atune_core::storage::{
            ClaimRequest, ClaimTarget, FinalizationIntent, ReservationOutcome,
            ReserveAndCreateRequest, StateBlob, TerminalOutcome, TerminalRequest,
        };
        use atune_core::study::StudyReader;

        let backend = Arc::new(MemStorage::new());
        let study = backend
            .create_study(StudyConfig::new("remote-multi-page-telemetry"))
            .unwrap();
        let first = backend.create_trial(study, None).unwrap();
        for _ in 0..512 {
            backend.create_trial(study, None).unwrap();
        }
        backend
            .put_state(
                constraint::constraint_scope(study, first.id),
                StateBlob::new(
                    CONSTRAINT_BLOB_KIND,
                    CONSTRAINT_BLOB_VERSION,
                    serde_json::json!({"values": []}),
                ),
            )
            .unwrap();

        let lifecycle = backend.trial_lifecycle().unwrap();
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1_000)))
            .unwrap()
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("the lifecycle budget admits one trial"),
        };
        let token = lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(71),
                10,
            ))
            .unwrap();
        lifecycle
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Failed("pending".to_owned())),
                FinalizationIntent::new(),
            )
            .unwrap();

        let remote = Arc::new(RemoteStorage::try_new_embedded(backend).unwrap());
        let reader = StudyReader::try_new(remote, study).unwrap();
        assert_eq!(reader.snapshot().view().len(), 514);
        assert_eq!(reader.snapshot().pending_finalizations().len(), 1);
    });

    let events = seen.events()?;
    let structural: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|event| {
            let metric = event.get("metric");
            matches!(
                metric,
                "snapshot_trials" | "snapshot_state_entries" | "snapshot_pending_outbox"
            )
            .then_some((metric, event.get("value")))
        })
        .collect();
    assert_eq!(
        structural,
        vec![
            (Metric::SnapshotTrials.name(), "514"),
            (Metric::SnapshotStateEntries.name(), "1"),
            (Metric::SnapshotPendingOutbox.name(), "1"),
        ],
        "multi-page remote hydration must preserve exact structural counts"
    );
    Ok(())
}

/// A whole `sync` walk restarts once when its page session expires, and only
/// once: with every continuation expiring, the first expiry is counted as one
/// restart and the second comes back as the page-session error itself rather
/// than as an exhausted restart budget.
#[test]
fn sync_restarts_an_expired_walk_once_then_returns_the_session_error() -> Result<(), &'static str> {
    open_the_global_gates();
    let capture = Capture::default();
    let seen = capture.clone();

    subscriber::with_default(capture, || {
        let backend = Arc::new(MemStorage::new());
        let study = backend
            .create_study(StudyConfig::new("sync-restart-budget"))
            .unwrap();
        // One more trial than a default page holds, so every walk continues.
        for _ in 0..513 {
            backend.create_trial(study, None).unwrap();
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let config = ServeConfig::new().with_page_session_ttl(Duration::ZERO);
        let _server = thread::spawn(move || remote::serve_with(backend, listener, config));
        let remote = RemoteStorage::try_new(addr).unwrap();
        let result = remote.sync(study, Cursor::BEGIN);
        assert!(
            matches!(
                &result,
                Err(error::Error::Storage(message))
                    if message.contains("page session restart required")
            ),
            "the second expiry is returned as the session error: {result:?}"
        );
    });

    let events = seen.events()?;
    let restarts = events
        .iter()
        .filter(|event| event.get("event") == "page_session_restart")
        .count();
    assert_eq!(restarts, 1, "exactly one restart is attempted and counted");
    Ok(())
}

/// An expired pinned page produces one explicit, bounded restart event. The
/// event carries only its closed reason and a join value; study/trial payloads
/// never enter the telemetry record.
#[test]
fn an_expired_page_emits_a_distinct_restart_event() -> Result<(), &'static str> {
    open_the_global_gates();
    let capture = Capture::default();
    let seen = capture.clone();

    subscriber::with_default(capture, || {
        let backend = Arc::new(MemStorage::new());
        let study = backend
            .create_study(StudyConfig::new("page-restart-telemetry"))
            .unwrap();
        backend.create_trial(study, None).unwrap();
        backend.create_trial(study, None).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let config = ServeConfig::new().with_page_session_ttl(Duration::ZERO);
        let _server = thread::spawn(move || remote::serve_with(backend, listener, config));
        let remote = RemoteStorage::try_new(addr).unwrap();
        let first = remote.sync_limited(study, Cursor::BEGIN, 1).unwrap();
        assert!(
            first.more,
            "the first page must retain an expiring continuation"
        );
        let result = remote.sync_limited(study, first.cursor, 1);
        assert!(
            matches!(result, Err(error::Error::Storage(message)) if message.contains("page session"))
        );
    });

    let events = seen.events()?;
    let restarts: Vec<&Event> = events
        .iter()
        .filter(|event| event.get("event") == "page_session_restart")
        .collect();
    assert_eq!(
        restarts.len(),
        1,
        "one bounded restart attempt is observable"
    );
    assert_eq!(restarts[0].get("reason"), "server_session_unavailable");
    assert_ne!(restarts[0].get("operation"), "0");
    let mut names: Vec<&str> = restarts[0].fields.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        vec!["event", "message", "operation", "reason"],
        "page restart telemetry has one closed, privacy-safe field set"
    );
    let restart_metrics: Vec<&Event> = events
        .iter()
        .filter(|event| event.get("metric") == Metric::RemotePageRestart.name())
        .collect();
    let [restart_metric] = restart_metrics.as_slice() else {
        panic!("expected exactly one restart metric");
    };
    assert_eq!(restart_metric.get("outcome"), "ok");
    assert_eq!(restart_metric.get("value"), "1");
    assert_eq!(
        restart_metric.get("operation"),
        restarts[0].get("operation")
    );
    Ok(())
}

/// Telemetry-off equivalence: with no subscriber installed, the same calls
/// return the same answers. A metric that could change a result would not be a
/// measurement.
#[test]
fn the_same_calls_behave_identically_with_no_subscriber_installed() -> Result<(), &'static str> {
    open_the_global_gates();
    let observed = {
        let capture = Capture::default();
        let seen = capture.clone();
        let trials = subscriber::with_default(capture, || -> Result<_, &'static str> {
            let remote = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
            let study = remote
                .create_study(StudyConfig::new("equivalence"))
                .unwrap();
            Ok((0..4)
                .map(|_| remote.create_trial(study, None).unwrap().number.get())
                .collect::<Vec<_>>())
        })?;
        assert!(
            !seen.events()?.is_empty(),
            "the observed run must be observed"
        );
        trials
    };

    let unobserved = {
        let remote = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
        let study = remote
            .create_study(StudyConfig::new("equivalence"))
            .unwrap();
        (0..4)
            .map(|_| remote.create_trial(study, None).unwrap().number.get())
            .collect::<Vec<_>>()
    };

    assert_eq!(observed, unobserved, "telemetry changed a result");
    Ok(())
}
