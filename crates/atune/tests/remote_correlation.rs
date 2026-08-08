//! The cross-process join: one trial lifecycle, correlated on both sides.
//!
//! This test needs a **global** subscriber, not the thread-local one the rest
//! of the telemetry tests use, because the half it is checking is emitted by
//! the server's own handler thread — which is exactly the point. A global
//! subscriber can be installed once per process, so this file is its own test
//! binary and holds one test.
#![cfg(feature = "remote")]
#![allow(clippy::unwrap_used, clippy::expect_used, reason = "tests may panic")]

use atune::remote::RemoteStorage;
use atune_core::objective::TrialCtx;
use atune_core::storage::MemStorage;
use atune_core::study::{Budget, Study, StudyConfig, StudyEvent};
use atune_core::telemetry::OperationId;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

/// One captured `atune::remote` event, reduced to its fields.
#[derive(Debug, Default, Clone)]
struct Event {
    fields: BTreeMap<String, String>,
}

impl Event {
    fn get(&self, name: &str) -> &str {
        self.fields.get(name).map_or("", String::as_str)
    }
}

impl tracing::field::Visit for Event {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn core::fmt::Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }
}

/// Keeps every `atune::remote` event, from whichever thread emits it.
#[derive(Debug, Default, Clone)]
struct Capture {
    events: Arc<Mutex<Vec<Event>>>,
}

impl tracing::Subscriber for Capture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "atune::remote"
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut captured = Event::default();
        event.record(&mut captured);
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(captured);
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

/// The id a study mints for one trial lifecycle is the id the storage server
/// logs for that lifecycle's requests.
///
/// This is the whole reason a correlation id sits on the wire next to the
/// replay key. The two sides share a process here — an embedded server — but
/// they are the same code paths a real deployment uses, and the id travels
/// through the serialized lifecycle envelope either way: the worker's observer
/// and the server's log can be joined on it afterwards.
#[test]
fn a_studys_operation_id_reaches_the_storage_server_that_serves_it() {
    let capture = Capture::default();
    let seen = capture.clone();
    tracing::subscriber::set_global_default(capture).expect("one subscriber, one test binary");

    let events: Arc<Mutex<Vec<StudyEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let collected = Arc::clone(&events);

    let remote = Arc::new(RemoteStorage::serve_embedded(Arc::new(MemStorage::new())).unwrap());
    let study = Study::builder()
        .storage(remote)
        .observer(Arc::new(move |event: &StudyEvent| {
            collected
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(*event);
        }))
        .budget(Budget::trials(2))
        .create(StudyConfig::new("correlated"))
        .unwrap();
    study
        .optimize(|_ctx: &mut TrialCtx<'_>| Ok(1.0.into()))
        .unwrap();

    // Every id the worker's own trial events carried.
    let worker_ids: Vec<u64> = events
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter_map(|event| match event {
            StudyEvent::TrialStateChanged { operation, .. } => Some(operation.get()),
            _ => None,
        })
        .filter(|id| *id != OperationId::NONE.get())
        .collect();
    assert!(
        !worker_ids.is_empty(),
        "the trials must have carried a correlation id at all"
    );

    // Every id the server logged for the lifecycle requests it served.
    let server_ids: Vec<u64> = seen
        .events
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter(|event| event.get("event") == "lifecycle_received")
        .filter_map(|event| event.get("operation").parse::<u64>().ok())
        .filter(|id| *id != OperationId::NONE.get())
        .collect();
    assert!(
        !server_ids.is_empty(),
        "the server logged no correlated lifecycle request; the id never crossed"
    );

    for id in &worker_ids {
        assert!(
            server_ids.contains(id),
            "operation {id} is in the worker's events but never reached the server: server saw \
             {server_ids:?}"
        );
    }
}
