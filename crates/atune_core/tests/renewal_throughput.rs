//! The lease-renewal throughput acceptance check:
//! one handle holds 64 live trials on an on-disk journal at the production
//! renewal interval, and the check reports the lease renewals a second the
//! journal sustained and the durable publications it took for them. Not a
//! benchmark: it is run once per change, on one host, to accept or refuse it.
//!
//! Ignored by default. The measured window comes from `ATUNE_RENEWAL_SECS`
//! (default 30); the journal lives under the system temp directory
//! (`TMPDIR`), so point that at the disk under test:
//!
//! ```text
//! ATUNE_RENEWAL_SECS=30 cargo +1.92.0 test --locked -p atune_core --release \
//!   --test renewal_throughput -- --ignored --nocapture
//! ```
//!
//! The summary line prints the window's wall-clock bounds in Unix
//! milliseconds, so a syscall trace of the run (`strace -f -ttt -e
//! trace=fsync,fdatasync`) can count the fsyncs inside it.
#![cfg(feature = "system")]

mod support;

use atune_core::storage::{JournalStorage, Storage};
use atune_core::study::{Study, StudyConfig};
use atune_core::telemetry::METRICS_TARGET;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use support::TempDir;

/// Live trials one handle holds, the soak's concurrency.
const LIVE: usize = 64;
/// Measured window when `ATUNE_RENEWAL_SECS` is unset.
const DEFAULT_SECS: u64 = 30;
/// Settling time between the last ask and the window.
const WARM_UP: Duration = Duration::from_secs(3);

/// Successful journal publications (`journal_bytes_staged`, one per durable
/// append or compaction) since the process started.
static PUBLISHED: AtomicU64 = AtomicU64::new(0);

/// Counts successful `journal_bytes_staged` metric events, process-wide.
struct PublicationCounter;

/// Reads one metric event's `metric` and `outcome` fields.
#[derive(Default)]
struct Fields {
    staged: bool,
    ok: bool,
}

impl tracing::field::Visit for Fields {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        match field.name() {
            "metric" => self.staged = value == "journal_bytes_staged",
            "outcome" => self.ok = value == "ok",
            _ => {}
        }
    }

    fn record_debug(&mut self, _field: &tracing::field::Field, _value: &dyn std::fmt::Debug) {}
}

impl tracing::Subscriber for PublicationCounter {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == METRICS_TARGET
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        if fields.staged && fields.ok {
            PUBLISHED.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

fn unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis())
}

/// A count as a float, for the report's rates; a window never counts 2^32.
fn as_f64(count: u64) -> f64 {
    u32::try_from(count).map_or(f64::INFINITY, f64::from)
}

#[test]
#[ignore = "acceptance measurement: run once per change with --ignored --nocapture"]
fn sixty_four_live_trials_renew_through_one_handle() {
    tracing::subscriber::set_global_default(PublicationCounter)
        .expect("this test target installs the only global subscriber");
    let secs: u64 = std::env::var("ATUNE_RENEWAL_SECS").map_or(DEFAULT_SECS, |value| {
        value
            .parse()
            .expect("ATUNE_RENEWAL_SECS is a whole number of seconds")
    });
    assert!(secs > 0, "ATUNE_RENEWAL_SECS must be positive");
    let dir = TempDir::new("renewal-throughput");
    let path = dir.join("study.jsonl");
    let storage: Arc<dyn Storage> = Arc::new(JournalStorage::try_new(&path).expect("open journal"));
    let study = Study::builder()
        .storage(Arc::clone(&storage))
        .create(StudyConfig::new("renewal-throughput"))
        .expect("create the study");
    let lifecycle = storage.trial_lifecycle().expect("a lifecycle journal");

    let live: Vec<_> = (0..LIVE)
        .map(|_| study.ask().expect("ask").expect("an unbounded budget"))
        .collect();
    let ids: Vec<_> = live.iter().map(|ctx| ctx.meta().id).collect();
    let renewed = || -> u64 {
        ids.iter()
            .map(|id| lifecycle.observe(*id).expect("observe").heartbeat_seq())
            .sum()
    };
    std::thread::sleep(WARM_UP);

    let (seq_before, published_before) = (renewed(), PUBLISHED.load(Ordering::SeqCst));
    let (started, started_unix) = (Instant::now(), unix_millis());
    std::thread::sleep(Duration::from_secs(secs));
    let (seq_after, published_after) = (renewed(), PUBLISHED.load(Ordering::SeqCst));
    let (elapsed, ended_unix) = (started.elapsed().as_secs_f64(), unix_millis());

    let lost = live
        .iter()
        .filter(|ctx| ctx.handoff_token().is_err())
        .count();
    for ctx in live {
        let _ = study.tell(ctx, 1.0.into());
    }
    let renewals = seq_after - seq_before;
    let publications = published_after - published_before;
    let (renewals_f, publications_f) = (as_f64(renewals), as_f64(publications));
    eprintln!(
        "renewal: live={LIVE} window={elapsed:.1}s window_unix_ms={started_unix}..{ended_unix} \
         renewals={renewals} renewals_per_s={:.1} demanded_per_s={LIVE} \
         publications={publications} publications_per_s={:.1} \
         renewals_per_publication={:.1} lost={lost}",
        renewals_f / elapsed,
        publications_f / elapsed,
        renewals_f / publications_f.max(1.0),
    );
    assert!(renewals > 0, "no lease renewed during the window");
    assert_eq!(lost, 0, "a lease was lost during the window");
}
