//! Lifecycle telemetry: an optimize run emits its claim and outbox measurements.

use crate::objective::TrialCtx;
use crate::study::{Budget, Study, StudyConfig};

/// A whole optimize run emits the lifecycle measurements, with honest outcomes.
///
/// The metric *shape* is pinned in `telemetry`'s own tests; what those cannot
/// show is that any code path ever emits one. A metric nothing records is a
/// dashboard that stays at zero and is read as "healthy".
#[test]
fn an_optimize_run_records_its_claim_and_outbox_measurements() {
    use crate::telemetry::{METRICS_TARGET, Metric};
    use std::sync::{Arc as StdArc, Mutex as StdMutex};

    #[derive(Debug, Default)]
    struct Seen {
        metrics: StdArc<StdMutex<Vec<(String, String)>>>,
    }

    #[derive(Debug, Default)]
    struct Row {
        metric: String,
        outcome: String,
    }

    impl tracing::field::Visit for Row {
        fn record_debug(&mut self, _field: &tracing::field::Field, _value: &dyn std::fmt::Debug) {}

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            match field.name() {
                "metric" => self.metric = value.to_owned(),
                "outcome" => self.outcome = value.to_owned(),
                _ => {}
            }
        }
    }

    impl tracing::Subscriber for Seen {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == METRICS_TARGET
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut row = Row::default();
            event.record(&mut row);
            self.metrics
                .lock()
                .expect("test metric capture mutex poisoned")
                .push((row.metric, row.outcome));
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    crate::telemetry::tests::open_global_gates();
    let seen = Seen::default();
    let rows = StdArc::clone(&seen.metrics);
    tracing::subscriber::with_default(seen, || {
        let study = Study::builder()
            .budget(Budget::new_with_trials(3))
            .create(StudyConfig::new("measured"))
            .unwrap();
        study
            .optimize(|_ctx: &mut TrialCtx<'_>| Ok(1.0.into()))
            .unwrap();
    });

    let rows = rows.lock().unwrap();
    let claims: Vec<&(String, String)> = rows
        .iter()
        .filter(|(metric, _)| metric == Metric::ClaimLatency.name())
        .collect();
    assert_eq!(
        claims.len(),
        3,
        "one measurement per claimed trial: {rows:?}"
    );
    assert!(
        claims.iter().all(|(_, outcome)| outcome == "ok"),
        "a healthy run claims cleanly: {claims:?}"
    );

    let lag: Vec<&(String, String)> = rows
        .iter()
        .filter(|(metric, _)| metric == Metric::OutboxLag.name())
        .collect();
    assert_eq!(lag.len(), 3, "one drain per finalized trial: {rows:?}");
    assert!(
        lag.iter().all(|(_, outcome)| outcome == "ok"),
        "nothing was left behind by a previous process: {lag:?}"
    );
}
