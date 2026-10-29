//! The `Drop`-cleanup event is a *string* contract with a log aggregator:
//! its target, its field names and the vocabulary of its constant-string
//! values are what an exporter binds to, and its privacy guarantee is what
//! makes it safe to send there. Both are pinned here so that changing
//! either is a visible, deliberate edit rather than a silent break.

const PARKED_CLOSE_CHILD_MODE: &str = "ATUNE_PY_PARKED_CLOSE_CHILD";
const PARKED_UNWIND_CHILD_MODE: &str = "ATUNE_PY_PARKED_UNWIND_CHILD";

use super::{CLEANUP_TARGET, ParkedTrial, Term, parse_term};
use atune_facade::atune_core::scheduler::{Command, Decision, Scheduler};
use atune_facade::atune_core::study::StudyView;
use atune_facade::atune_core::telemetry::OperationId;
use atune_facade::atune_core::trial::TrialMeta;
use atune_facade::atune_core::trial::{TrialDelta, TrialRecord, TrialTemplate};
use atune_facade::id::{StudyId, TrialId};
use atune_facade::storage::{
    AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation, FinalizationToken,
    FinalizedStateRequest, LeaseObservation, MemStorage, OutboxAdvanceRequest,
    OutboxEffectCompletion, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase,
    OutboxRecord, RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest,
    Scope, StateBlob, Storage, StudyCatalog, TerminalRequest, TrialLifecycleStorage,
    TrialOwnerToken,
};
use atune_facade::trial::{FrozenTrial, TrialState};
use atune_facade::{Distribution, ParamValue, Result, StudyConfig, UserAttrs};
use pyo3::prelude::Python;
use pyo3::types::PyFloat;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Fault selector: the backend behaves exactly like the real thing.
const FAULT_NONE: u8 = 0;
/// The durable terminal commit fails; the outbox replay still succeeds.
const FAULT_TERMINAL: u8 = 1;
/// The terminal commit fails and so does the outbox replay behind it.
const FAULT_TERMINAL_AND_REPLAY: u8 = 2;

/// What a broken backend puts in `Error::Storage`, shaped like the real
/// thing.
///
/// The remote backend renders its `atune://` endpoint into that variant and
/// the journal backend renders its file, which is precisely why the
/// variant's rendered message must never be logged. Injecting both shapes
/// at once gives the privacy assertions something concrete to hunt for
/// instead of asserting the absence of nothing in particular.
const LEAKY_BACKEND_MESSAGE: &str = "atune://worker.invalid:7777 lost while writing /tmp/study.atj";

/// The substrings that must never appear anywhere in an emitted event.
const FORBIDDEN_FRAGMENTS: [&str; 5] = [
    "atune://",
    "worker.invalid",
    "/tmp",
    ".atj",
    LEAKY_BACKEND_MESSAGE,
];

#[derive(Debug)]
struct PanicOnTrialEnd {
    armed: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
}

impl Scheduler for PanicOnTrialEnd {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<Vec<Command>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert!(
            !self.armed.load(Ordering::SeqCst),
            "scheduler finalizer must not run during frame unwind"
        );
        Ok(Vec::new())
    }
}

/// One captured event: field names in emission order and their values.
#[derive(Debug, Default)]
struct CapturedEvent {
    /// Field names, in the order the callsite declared them.
    fields: Vec<String>,
    /// Rendered field values, parallel to `fields`.
    values: Vec<String>,
}

impl tracing::field::Visit for CapturedEvent {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn core::fmt::Debug) {
        self.fields.push(field.name().to_owned());
        self.values.push(format!("{value:?}"));
    }

    // An aggregator stores a string field as the bare string, not as its
    // `Debug` rendering; capturing it the same way keeps the privacy
    // assertions honest about what would actually be shipped.
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.fields.push(field.name().to_owned());
        self.values.push(value.to_owned());
    }
}

/// A subscriber that keeps every cleanup event and ignores everything else.
///
/// Modelled on the one in `atune_core::telemetry`'s own tests, which is
/// private to that crate; the field-capturing shape is small enough that
/// owning a copy costs less than a seam across a crate boundary would.
#[derive(Debug, Default)]
struct Capture {
    /// Events seen on the cleanup target, in order.
    events: Arc<Mutex<Vec<CapturedEvent>>>,
}

impl tracing::Subscriber for Capture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == CLEANUP_TARGET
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
            .expect("event capture mutex stays healthy")
            .push(captured);
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

/// [`MemStorage`], breakable on the finalization path only.
///
/// `atune_py` had no way to simulate a failing backend before this, and the
/// failure this guards against — a backend that dies *during* finalization —
/// cannot be produced by driving the public Python surface, because every
/// public path either finalizes successfully or never starts. Injecting the
/// fault at the two storage calls `finalize_owned` and
/// `recover_finalizations` make is therefore the smallest honest way to
/// reach the emit site. The switch is armed after `ask`, so trial creation
/// and the claim run against an unbroken backend.
#[derive(Debug)]
struct FailingStorage {
    /// The real backend everything delegates to.
    inner: MemStorage,
    /// Which fault is currently armed.
    fault: Arc<AtomicU8>,
}

impl FailingStorage {
    /// A backend that breaks whatever `fault` currently selects.
    fn new(fault: &Arc<AtomicU8>) -> Self {
        Self {
            inner: MemStorage::new(),
            fault: Arc::clone(fault),
        }
    }

    /// The injected backend failure, shaped like a real one.
    fn injected() -> atune_facade::Error {
        atune_facade::Error::Storage(LEAKY_BACKEND_MESSAGE.to_owned())
    }

    /// Whether the durable terminal commit is currently broken.
    fn breaks_terminal(&self) -> bool {
        matches!(
            self.fault.load(Ordering::SeqCst),
            FAULT_TERMINAL | FAULT_TERMINAL_AND_REPLAY
        )
    }

    /// Whether the outbox replay behind it is currently broken.
    fn breaks_replay(&self) -> bool {
        self.fault.load(Ordering::SeqCst) == FAULT_TERMINAL_AND_REPLAY
    }
}

impl Storage for FailingStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        self.inner.study_user_attrs(study)
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        self.inner.set_study_user_attr(study, key, value)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        self.inner.write_params(trial, batch)
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.inner.report(trial, step, values)
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.inner.set_values(trial, values)
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.inner.set_error(trial, message)
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }

    fn set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        self.inner.set_trial_user_attr(trial, key, value)
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
        self.inner.study_catalog()
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

impl TrialLifecycleStorage for FailingStorage {
    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        self.inner.observe_finalization(study)
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        self.inner.acquire_finalization(request)
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        self.inner.renew_finalization(token)
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        self.inner.release_finalization(token)
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        self.inner.mutate_owned(owner, request)
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        if self.breaks_terminal() {
            return Err(Self::injected());
        }
        self.inner
            .terminal_with_intent_owned(owner, request, intent)
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        operation: OperationId,
    ) -> Result<OutboxPhase> {
        self.inner.advance_outbox_owned(owner, request, operation)
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        if self.breaks_replay() {
            return Err(Self::injected());
        }
        self.inner.list_outbox_page(request)
    }

    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        TrialLifecycleStorage::reserve_and_create_if_budget(&self.inner, request)
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        TrialLifecycleStorage::abandon(&self.inner, request)
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        TrialLifecycleStorage::observe(&self.inner, trial)
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        TrialLifecycleStorage::claim(&self.inner, request)
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        TrialLifecycleStorage::renew(&self.inner, request)
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        TrialLifecycleStorage::fail_stale(&self.inner, request)
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        TrialLifecycleStorage::fenced_mutate(&self.inner, request)
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        TrialLifecycleStorage::terminal(&self.inner, request)
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        if self.breaks_terminal() {
            return Err(Self::injected());
        }
        TrialLifecycleStorage::terminal_with_intent(&self.inner, request, intent)
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        TrialLifecycleStorage::advance_outbox(&self.inner, request)
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        TrialLifecycleStorage::get_outbox(&self.inner, key)
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        if self.breaks_replay() {
            return Err(Self::injected());
        }
        TrialLifecycleStorage::list_outbox(&self.inner)
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        TrialLifecycleStorage::complete_outbox_effect(&self.inner, request)
    }

    fn create_replacement(&self, effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        TrialLifecycleStorage::create_replacement(&self.inner, effect)
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        TrialLifecycleStorage::put_finalized_state(&self.inner, request)
    }
}

/// Asks for one trial, parks it the way the binding does, arms `fault`, and
/// drops the owner — the exact sequence a Python `Trial` released without
/// `tell()` produces.
///
/// Returns the states the study's trials ended in, so a caller can assert
/// that the *behaviour* of the drop is unchanged by telemetry.
fn park_then_drop(fault: &Arc<AtomicU8>, armed: u8) -> Vec<TrialState> {
    let storage = Arc::new(FailingStorage::new(fault));
    let study = Arc::new(
        atune_facade::Study::builder()
            .storage(storage)
            .create(StudyConfig::new("adp-04"))
            .expect("the study is created against an unbroken backend"),
    );
    let owner = {
        let ctx = study
            .ask()
            .expect("ask succeeds before any fault is armed")
            .expect("the default budget yields a trial");
        ParkedTrial::try_new(ctx, Arc::clone(&study)).expect("the context hands off its token")
    };
    fault.store(armed, Ordering::SeqCst);
    drop(owner);
    fault.store(FAULT_NONE, Ordering::SeqCst);
    study
        .view()
        .expect("the view reads an unbroken backend")
        .all()
        .map(|trial| trial.state)
        .collect()
}

/// Runs `body` with a capturing subscriber installed and returns what it saw.
fn captured(body: impl FnOnce()) -> Vec<CapturedEvent> {
    let events = Arc::new(Mutex::new(Vec::new()));
    let subscriber = Capture {
        events: Arc::clone(&events),
    };
    tracing::subscriber::with_default(subscriber, body);
    let mut events = events.lock().expect("captured events mutex stays healthy");
    core::mem::take(&mut events)
}

/// Re-entering a live context on the owner thread is refused rather than
/// aliased.
///
/// The realistic trigger is a garbage collection: a `Trial` method allocates
/// a Python object, the allocation drives a collection, and the collection
/// runs a `__del__` that calls back into the same `Trial`. That path is
/// asserted here at the seam instead of through `CPython`, because reproducing
/// it through the collector means pinning *when* a collection happens — the
/// one thing `CPython` does not promise. The condition the guard exists for is
/// exactly this: `with_ctx` entered while `with_ctx` is on the stack.
///
/// Without the guard the borrowed path hands out a second `&mut TrialCtx`
/// while the first is live, which is undefined behaviour and, on
/// `Trial.params`, a live iteration of the very map a re-entrant `suggest`
/// inserts into. The parked path is not unsound — its `Mutex` prevents the
/// second `&mut` — but `std`'s mutex is not reentrant, so it would hang on a
/// lock only this thread can release.
#[test]
fn a_re_entered_context_is_refused_on_both_owner_kinds() {
    // The refusal is a `PyErr`, so rendering one needs a live interpreter.
    crate::init_python();
    let storage = Arc::new(FailingStorage::new(&Arc::new(AtomicU8::new(FAULT_NONE))));
    let study = Arc::new(
        atune_facade::Study::builder()
            .storage(storage)
            .create(StudyConfig::new("reentrancy"))
            .expect("the study is created against an unbroken backend"),
    );

    // The borrowed owner: the shape `optimize` hands to a Python objective.
    {
        let mut ctx = study
            .ask()
            .expect("ask succeeds")
            .expect("the default budget yields a trial");
        let (borrowed, _active) = super::BorrowedCtx::new(&mut ctx);
        let outcome = borrowed.with_ctx(|_outer| {
            let inner = borrowed.with_ctx(|_inner| Ok(()));
            Ok(inner)
        });
        let inner = outcome.expect("the outer call itself succeeds");
        let error = inner.expect_err("the inner call must be refused");
        assert!(
            Python::attach(|_| error.to_string()).contains("already in use"),
            "the refusal names the mechanism: {error}"
        );
        // And the flag is released, so the next ordinary call still works.
        borrowed
            .with_ctx(|_| Ok(()))
            .expect("a later call is unaffected by the refused one");
    }

    // The parked owner: the shape `ask`/`tell` hands to Python.
    let owner = {
        let ctx = study
            .ask()
            .expect("ask succeeds")
            .expect("the default budget yields a trial");
        ParkedTrial::try_new(ctx, Arc::clone(&study)).expect("the context hands off its token")
    };
    let outcome = owner.with_ctx(|_outer| {
        let inner = owner.with_ctx(|_inner| Ok(()));
        Ok(inner)
    });
    let inner = outcome.expect("the outer call itself succeeds");
    let error = inner.expect_err("the inner call must be refused, not deadlock");
    assert!(
        Python::attach(|_| error.to_string()).contains("already in use"),
        "the refusal names the mechanism: {error}"
    );
    owner
        .with_ctx(|_| Ok(()))
        .expect("a later call is unaffected by the refused one");
}

/// A close requested by Python finalization can run while a parked getter
/// still holds the context. Run each case in a bounded child: the original
/// bug recursively locked `ctx`, which otherwise hangs the whole test
/// process and every test behind it.
#[test]
fn parked_close_during_with_ctx_is_deferred_through_all_exits() {
    const TEST_NAME: &str =
        "ownership::tests::parked_close_during_with_ctx_is_deferred_through_all_exits";

    if let Ok(mode) = std::env::var(PARKED_CLOSE_CHILD_MODE) {
        parked_close_child(&mode);
        return;
    }

    for mode in [
        "ok",
        "error",
        "unwind",
        "foreign-close",
        "retire",
        "successful-close",
        "error-control",
        "unwind-control",
        "noisy",
    ] {
        let mut child = std::process::Command::new(
            std::env::current_exe().expect("test executable path is available"),
        )
        .arg("--exact")
        .arg(TEST_NAME)
        .arg("--nocapture")
        .env(PARKED_CLOSE_CHILD_MODE, mode)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("bounded regression child starts");
        let mut stdout = child
            .stdout
            .take()
            .expect("regression child stdout is piped");
        let stdout_reader = std::thread::spawn(move || {
            use std::io::Read;

            let mut output = Vec::new();
            stdout.read_to_end(&mut output).map(|_| output)
        });
        let mut stderr = child
            .stderr
            .take()
            .expect("regression child stderr is piped");
        let stderr_reader = std::thread::spawn(move || {
            use std::io::Read;

            let mut output = Vec::new();
            stderr.read_to_end(&mut output).map(|_| output)
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let status = loop {
            if let Some(status) = child.try_wait().expect("child status is readable") {
                break status;
            }
            if std::time::Instant::now() >= deadline {
                child.kill().expect("hung regression child is stopped");
                child.wait().expect("stopped regression child is reaped");
                let stdout = stdout_reader
                    .join()
                    .expect("stdout reader finishes after child termination")
                    .expect("stdout is readable");
                let stderr = stderr_reader
                    .join()
                    .expect("stderr reader finishes after child termination")
                    .expect("stderr is readable");
                panic!(
                    "parked close {mode:?} child exceeded five seconds\nstdout:\n{}\nstderr:\n{}",
                    String::from_utf8_lossy(&stdout),
                    String::from_utf8_lossy(&stderr),
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let stdout = stdout_reader
            .join()
            .expect("stdout reader finishes after child exit")
            .expect("stdout is readable");
        let stderr = stderr_reader
            .join()
            .expect("stderr reader finishes after child exit")
            .expect("stderr is readable");
        assert_parked_close_child_output(mode, status, &stdout, &stderr, TEST_NAME);
    }
}

fn assert_parked_close_child_output(
    mode: &str,
    status: std::process::ExitStatus,
    stdout: &[u8],
    stderr: &[u8],
    test_name: &str,
) {
    let stdout = String::from_utf8_lossy(stdout);
    let stderr = String::from_utf8_lossy(stderr);
    assert!(
        status.success(),
        "parked close {mode:?} child failed ({status})\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("1 passed; 0 failed") && stdout.contains(test_name),
        "parked close {mode:?} child did not run the exact regression test:\n{stdout}"
    );
    if mode == "noisy" {
        assert!(
            stdout.contains("NOISY_STDOUT_END") && stderr.contains("NOISY_STDERR_END"),
            "noisy child output was truncated\nstdout ends with: {}\nstderr ends with: {}",
            stdout
                .chars()
                .rev()
                .take(80)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>(),
            stderr
                .chars()
                .rev()
                .take(80)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>(),
        );
    }
}

fn parked_close_child(mode: &str) {
    crate::init_python();
    if mode == "noisy" {
        use std::io::Write;

        std::thread::scope(|scope| {
            let payload = vec![b'x'; 256 * 1024];
            let stderr_payload = payload.clone();
            scope.spawn(move || {
                let stdout = std::io::stdout();
                let mut stdout = stdout.lock();
                stdout.write_all(b"NOISY_STDOUT_BEGIN\n").unwrap();
                stdout.write_all(&payload).unwrap();
                stdout.write_all(b"\nNOISY_STDOUT_END\n").unwrap();
            });
            scope.spawn(move || {
                let stderr = std::io::stderr();
                let mut stderr = stderr.lock();
                stderr.write_all(b"NOISY_STDERR_BEGIN\n").unwrap();
                stderr.write_all(&stderr_payload).unwrap();
                stderr.write_all(b"\nNOISY_STDERR_END\n").unwrap();
            });
        });
        return;
    }
    if matches!(mode, "unwind" | "unwind-control") {
        parked_close_unwind_child(mode);
        return;
    }
    let (owner, study, fault) = parked_close_fixture();
    let injected_fault = if mode == "successful-close" {
        FAULT_NONE
    } else {
        FAULT_TERMINAL
    };
    fault.store(injected_fault, Ordering::SeqCst);
    let events = exercise_parked_close(&owner, mode);
    assert_parked_close_result(&owner, &study, mode, &events);
}

/// Lets the test harness thread observe an owner after its frame unwinds,
/// while keeping the owner and its context on the thread that created them.
/// This destructor only records observations; it never asserts or poisons a
/// lock while the worker is already unwinding.
struct UnwindObservation {
    owner: Arc<ParkedTrial>,
    mode: &'static str,
    observed: Arc<AtomicU8>,
}

impl Drop for UnwindObservation {
    fn drop(&mut self) {
        let observed = match self.mode {
            "unwind" => match self.owner.is_active() {
                Ok(false) => 1,
                Ok(true) | Err(_) => 2,
            },
            "unwind-control" => match self.owner.with_ctx(|_| Ok(())) {
                Ok(()) => 3,
                Err(_) => 4,
            },
            _ => 5,
        };
        self.observed.store(observed, Ordering::SeqCst);
    }
}

/// Uses the worker's join result as the panic boundary. The parked owner and
/// borrowed context are both made on that worker, so the test never probes
/// the owner from a foreign thread.
fn parked_close_unwind_child(mode: &str) {
    let observed = Arc::new(AtomicU8::new(0));
    let observed_by_worker = Arc::clone(&observed);
    let (study_tx, study_rx) = std::sync::mpsc::channel();
    let mode_for_worker = mode.to_owned();
    let worker = std::thread::spawn(move || {
        let fault = Arc::new(AtomicU8::new(FAULT_NONE));
        let storage = Arc::new(FailingStorage::new(&fault));
        let study = Arc::new(
            atune_facade::Study::builder()
                .storage(storage)
                .create(StudyConfig::new("parked-close-unwind"))
                .expect("study creation succeeds"),
        );
        let ctx = study
            .ask()
            .expect("ask succeeds")
            .expect("default budget yields a trial");
        let owner =
            ParkedTrial::try_new(ctx, Arc::clone(&study)).expect("the context hands off its token");
        study_tx
            .send(Arc::clone(&study))
            .expect("test harness receives the study before unwind");
        let _observation = UnwindObservation {
            owner: Arc::clone(&owner),
            mode: if mode_for_worker == "unwind" {
                "unwind"
            } else {
                "unwind-control"
            },
            observed: observed_by_worker,
        };
        owner
            .with_ctx(|_| -> pyo3::PyResult<()> {
                if mode_for_worker == "unwind" {
                    owner.close().expect("close intent is recorded");
                    panic!("expected context unwind");
                }
                panic!("expected recoverable context unwind");
            })
            .expect("unreachable after the injected unwind");
    });

    let study = study_rx
        .recv()
        .expect("worker publishes the study before unwinding");
    let panic = worker.join().expect_err("worker preserves its frame panic");
    let expected = if mode == "unwind" {
        "expected context unwind"
    } else {
        "expected recoverable context unwind"
    };
    assert_eq!(
        panic.downcast_ref::<&str>(),
        Some(&expected),
        "the frame panic reaches the thread boundary"
    );
    let expected_observation = if mode == "unwind" { 1 } else { 3 };
    assert_eq!(
        observed.load(Ordering::SeqCst),
        expected_observation,
        "frame unwind releases the borrow; a queued close stays inactive"
    );
    assert_eq!(
        study
            .view()
            .expect("study view reads durable state")
            .all()
            .map(|trial| trial.state)
            .collect::<Vec<_>>(),
        vec![TrialState::Running],
        "cleanup is deferred while the owner is dropped during unwind"
    );
}

fn parked_close_fixture() -> (Arc<ParkedTrial>, Arc<atune_facade::Study>, Arc<AtomicU8>) {
    let fault = Arc::new(AtomicU8::new(FAULT_NONE));
    let storage = Arc::new(FailingStorage::new(&fault));
    let study = Arc::new(
        atune_facade::Study::builder()
            .storage(storage)
            .create(StudyConfig::new("parked-close-reentry"))
            .expect("the study is created before the terminalization fault"),
    );
    let owner = {
        let ctx = study
            .ask()
            .expect("ask succeeds")
            .expect("the default budget yields a trial");
        ParkedTrial::try_new(ctx, Arc::clone(&study)).expect("the context hands off its token")
    };
    (owner, study, fault)
}

fn exercise_parked_close(owner: &Arc<ParkedTrial>, mode: &str) -> Vec<CapturedEvent> {
    use pyo3::exceptions::PyRuntimeError;

    captured(|| match mode {
        "ok" => {
            owner
                .with_ctx(|_| {
                    owner.close().expect("close is queued");
                    let error = owner
                        .with_ctx(|_| Ok(()))
                        .expect_err("a queued close expires nested access immediately");
                    assert!(
                        Python::attach(|_| error.to_string()).contains("no longer active"),
                        "queued close reports expiration rather than re-entry: {error}"
                    );
                    owner.close().expect("close is queued");
                    Ok(())
                })
                .expect("a close request does not change the operation result");
        }
        "error" => {
            let error: pyo3::PyResult<()> = owner.with_ctx(|_| {
                owner.close().expect("close is queued");
                Err(PyRuntimeError::new_err("expected context error"))
            });
            error.expect_err("the closure error is preserved");
        }
        "foreign-close" => {
            owner
                .with_ctx(|_| {
                    let foreign = Arc::clone(owner);
                    std::thread::spawn(move || foreign.close())
                        .join()
                        .expect("foreign close thread completes")
                        .expect("foreign close request completes without the context lock");
                    assert!(
                        !owner.is_active().expect("ownership state is healthy"),
                        "queued close expires the owner at once"
                    );
                    Ok(())
                })
                .expect("foreign close drains after the operation releases its borrow");
        }
        "retire" => {
            owner
                .with_ctx(|_| {
                    owner.retire().expect("retire is queued");
                    owner.close().expect("the first intent remains retirement");
                    assert!(
                        !owner.is_active().expect("ownership state is healthy"),
                        "retire is immediately visible"
                    );
                    Ok(())
                })
                .expect("retire drains after the operation releases its borrow");
        }
        "successful-close" => {
            owner
                .with_ctx(|_| {
                    owner.close().expect("close is queued");
                    owner.close().expect("repeated close is harmless");
                    Ok(())
                })
                .expect("successful close drains after the operation releases its borrow");
        }
        "error-control" => {
            let error: pyo3::PyResult<()> = owner.with_ctx(|_| {
                Err(PyRuntimeError::new_err(
                    "expected recoverable context error",
                ))
            });
            error.expect_err("the context error is preserved");
            owner
                .with_ctx(|_| Ok(()))
                .expect("a recoverable error without close restores the context");
            owner.close().expect("close is queued");
        }
        _ => panic!("unknown parked-close child mode: {mode}"),
    })
}

fn assert_parked_close_result(
    owner: &ParkedTrial,
    study: &atune_facade::Study,
    mode: &str,
    events: &[CapturedEvent],
) {
    if mode != "retire" {
        owner.close().expect("close is idempotent");
    }
    assert!(
        !owner.is_active().expect("ownership state is healthy"),
        "close retires the parked owner"
    );
    if mode == "retire" {
        assert!(events.is_empty(), "retirement never finalizes the trial");
    } else {
        let error = owner
            .with_ctx(|_| Ok(()))
            .expect_err("a closed parked owner cannot be entered again");
        assert!(
            Python::attach(|_| error.to_string()).contains("no longer active"),
            "the retired owner reports named expiration: {error}"
        );
        if mode == "successful-close" {
            assert!(events.is_empty(), "healthy terminalization is silent");
        } else {
            assert_eq!(events.len(), 1, "failed terminalization is attempted once");
        }
        let states = study
            .view()
            .expect("the recovered durable state can be read")
            .all()
            .map(|trial| trial.state)
            .collect::<Vec<_>>();
        let expected = if mode == "successful-close" {
            TrialState::Failed
        } else {
            TrialState::Running
        };
        assert_eq!(states, vec![expected]);
    }
}

#[test]
fn parked_close_during_unwind_defers_scheduler_finalization() {
    if std::env::var_os(PARKED_UNWIND_CHILD_MODE).is_none() {
        let output = std::process::Command::new(
            std::env::current_exe().expect("test executable path is available"),
        )
        .arg("--exact")
        .arg("ownership::tests::parked_close_during_unwind_defers_scheduler_finalization")
        .arg("--nocapture")
        .env(PARKED_UNWIND_CHILD_MODE, "run")
        .output()
        .expect("unwind regression child starts");
        assert!(
            output.status.success(),
            "unwind regression child failed ({})\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
            "unwind regression child did not run the exact test:\n{}",
            String::from_utf8_lossy(&output.stdout),
        );
        return;
    }

    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let scheduler = Arc::new(PanicOnTrialEnd {
        armed: Arc::clone(&armed),
        calls: Arc::clone(&calls),
    });
    let (owner_tx, owner_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let study = Arc::new(
            atune_facade::Study::builder()
                .scheduler(scheduler)
                .create(StudyConfig::new("parked-unwind-finalization"))
                .expect("study creation succeeds"),
        );
        let ctx = study
            .ask()
            .expect("ask succeeds")
            .expect("default budget yields a trial");
        let owner =
            ParkedTrial::try_new(ctx, Arc::clone(&study)).expect("the context hands off its token");
        owner_tx
            .send((Arc::clone(&owner), Arc::clone(&study)))
            .expect("test thread receives the owner before unwind");
        let _ = owner.with_ctx(|_| -> pyo3::PyResult<()> {
            owner.close().expect("close intent is recorded");
            panic!("original frame panic");
        });
    });

    let (owner, study) = owner_rx.recv().expect("owner is published before unwind");
    let panic = worker
        .join()
        .expect_err("worker preserves its original panic");
    assert_eq!(
        panic.downcast_ref::<&str>(),
        Some(&"original frame panic"),
        "the frame panic remains the join result",
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "callback was never entered"
    );
    assert!(!owner.is_active().expect("owner state remains readable"));
    assert!(
        owner.with_ctx(|_| Ok(())).is_err(),
        "the unwound frame released its active borrow"
    );
    let states = study
        .view()
        .expect("study view reads durable state")
        .all()
        .map(|trial| trial.state)
        .collect::<Vec<_>>();
    assert_eq!(states, vec![TrialState::Running]);

    // Let ordinary last-owner Drop finish cleanup after the unwind has ended.
    armed.store(false, Ordering::SeqCst);
    drop(owner);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn wrong_thread_error_is_explicit() {
    crate::init_python();
    Python::attach(|_| {
        assert!(
            super::wrong_thread("Trial")
                .to_string()
                .contains("another thread")
        );
    });
}

#[test]
fn a_failed_cleanup_on_drop_emits_exactly_one_event_with_the_contracted_fields() {
    let fault = Arc::new(AtomicU8::new(FAULT_NONE));
    let events = captured(|| {
        park_then_drop(&fault, FAULT_TERMINAL);
    });

    assert_eq!(events.len(), 1, "one failed cleanup records one event");
    assert_eq!(
        events[0].fields,
        [
            "trial",
            "worker",
            "operation",
            "error",
            "recovery",
            "recovery_error"
        ],
        "the cleanup field set is the aggregator's contract and is fixed"
    );
    assert_eq!(
        events[0].values[2], "0",
        "the operation id is the honest reserved NONE, never a minted one"
    );
    assert_eq!(
        events[0].values[3], "storage",
        "a backend failure is reported as its variant, not its message"
    );
    assert_eq!(
        events[0].values[4], "ok",
        "the outbox replay is the second boundary and it worked here"
    );
    assert_eq!(
        events[0].values[5], "none",
        "`none` is what a successful replay leaves in the error slot"
    );
    assert!(
        events[0].values[0].parse::<u64>().is_ok() && events[0].values[1].parse::<u64>().is_ok(),
        "the trial and worker join keys are bare integers: {:?}",
        events[0].values
    );
}

#[test]
fn a_cleanup_event_never_carries_the_backend_message_that_caused_it() {
    let fault = Arc::new(AtomicU8::new(FAULT_NONE));
    for armed in [FAULT_TERMINAL, FAULT_TERMINAL_AND_REPLAY] {
        let events = captured(|| {
            park_then_drop(&fault, armed);
        });
        assert_eq!(events.len(), 1, "fault {armed} records one event");
        let rendered = format!("{:?}{:?}", events[0].fields, events[0].values);
        for fragment in FORBIDDEN_FRAGMENTS {
            assert!(
                !rendered.contains(fragment),
                "fault {armed} leaked {fragment:?} into {rendered}"
            );
        }
    }
}

#[test]
fn a_replay_that_also_fails_is_reported_as_a_failed_recovery() {
    let fault = Arc::new(AtomicU8::new(FAULT_NONE));
    let events = captured(|| {
        park_then_drop(&fault, FAULT_TERMINAL_AND_REPLAY);
    });

    assert_eq!(
        events.len(),
        1,
        "both boundaries failing is still one event"
    );
    assert_eq!(
        events[0].values[4], "failed",
        "a broken second boundary must not read as a recovery"
    );
    assert_eq!(
        events[0].values[5], "storage",
        "the replay failure is reported as its variant too"
    );
}

#[test]
fn a_healthy_drop_emits_no_cleanup_event_at_all() {
    let fault = Arc::new(AtomicU8::new(FAULT_NONE));
    let states = Mutex::new(Vec::new());
    let events = captured(|| {
        *states.lock().expect("state capture mutex stays healthy") =
            park_then_drop(&fault, FAULT_NONE);
    });

    assert!(
        events.is_empty(),
        "deterministic cleanup is not news: {events:?}"
    );
    assert_eq!(
        *states.lock().expect("state capture mutex stays healthy"),
        vec![TrialState::Failed],
        "the abandoned trial is still terminalized"
    );
}

#[test]
fn dropping_behaves_identically_whether_or_not_a_subscriber_is_installed() {
    let fault = Arc::new(AtomicU8::new(FAULT_NONE));
    for armed in [FAULT_NONE, FAULT_TERMINAL, FAULT_TERMINAL_AND_REPLAY] {
        let without = park_then_drop(&fault, armed);
        let with = Mutex::new(Vec::new());
        let events = captured(|| {
            *with.lock().expect("state capture mutex stays healthy") =
                park_then_drop(&fault, armed);
        });
        assert_eq!(
            without,
            *with.lock().expect("state capture mutex stays healthy"),
            "fault {armed} must reach the same durable states either way"
        );
        assert_eq!(
            events.len(),
            usize::from(armed != FAULT_NONE),
            "fault {armed} must emit only when the cleanup actually failed"
        );
    }
}

/// Poisons only the slot mutex while leaving the context itself parked or in
/// a frame-owned local. The poisoned guard is never returned to the caller.
fn poison_parked_slot(owner: &ParkedTrial) {
    std::thread::scope(|scope| {
        let poisoner = scope.spawn(|| {
            owner.poison_slot_for_test();
        });
        assert!(
            poisoner.join().is_err(),
            "poisoning thread panics under lock"
        );
    });
}

#[test]
fn poisoned_parked_slot_errors_and_last_owner_drop_finalizes_once() {
    crate::init_python();
    let (owner, study, fault) = parked_close_fixture();
    fault.store(FAULT_TERMINAL, Ordering::SeqCst);
    poison_parked_slot(&owner);

    let access_error = owner
        .with_ctx(|_| Ok(()))
        .expect_err("poisoned ownership state refuses context access");
    assert!(
        Python::attach(|_| access_error.to_string()).contains("ownership state is poisoned"),
        "poison is surfaced as a typed Python error"
    );
    assert!(
        owner.is_active().is_err(),
        "activity reads report slot poison"
    );
    std::thread::scope(|scope| {
        let barrier = Arc::new(std::sync::Barrier::new(9));
        for _ in 0..8 {
            let owner = Arc::clone(&owner);
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                barrier.wait();
                assert!(owner.close().is_err(), "ordinary close reports slot poison");
            });
        }
        barrier.wait();
    });
    assert_eq!(
        study
            .view()
            .expect("the study remains readable")
            .all()
            .next()
            .map(|trial| trial.state),
        Some(TrialState::Running),
        "close is deferred while the poisoned slot still owns the context"
    );

    let events = captured(|| drop(owner));
    assert_eq!(events.len(), 1, "the atomic claim permits one finalization");
    assert_eq!(
        study
            .view()
            .expect("the study remains readable")
            .all()
            .next()
            .map(|trial| trial.state),
        Some(TrialState::Running),
        "the injected backend failure remains visible"
    );
}

#[test]
fn poisoned_frame_defaults_to_close_but_preserves_an_earlier_retire() {
    crate::init_python();

    let (owner, study, _fault) = parked_close_fixture();
    captured(|| {
        owner
            .with_ctx(|_| {
                poison_parked_slot(&owner);
                Ok(())
            })
            .expect("a frame can release its context after slot poison");
    });
    assert_eq!(
        study
            .view()
            .expect("the study remains readable")
            .all()
            .next()
            .map(|trial| trial.state),
        Some(TrialState::Failed),
        "a poisoned frame cannot restore its context and terminalizes it"
    );

    let (owner, study, _fault) = parked_close_fixture();
    let events = captured(|| {
        owner
            .with_ctx(|ctx| {
                study
                    .tell_failed_recoverable(ctx, "already terminal")
                    .map_err(crate::errors::err_to_py)?;
                owner.retire()?;
                poison_parked_slot(&owner);
                Ok(())
            })
            .expect("retire wins over poison fallback close");
    });
    assert!(
        events.is_empty(),
        "retirement does not run cleanup finalization"
    );
    assert_eq!(
        study
            .view()
            .expect("the study remains readable")
            .all()
            .next()
            .map(|trial| trial.state),
        Some(TrialState::Failed),
        "poison cleanup preserves the terminal state already committed"
    );
}

#[test]
fn explicit_complete_state_uses_the_default_value_validation() {
    crate::init_python();
    Python::attach(|py| {
        let value = PyFloat::new(py, 3.5);
        let term = parse_term(Some(value.as_any()), Some("complete"), 1)
            .expect("explicit completion accepts the objective values");
        assert!(
            matches!(&term, Term::Complete(outcome) if outcome.values() == [3.5]),
            "explicit completion records the supplied objective: {term:?}"
        );
        let _ = parse_term(Some(value.as_any()), Some("complete"), 2)
            .expect_err("explicit completion checks the objective count");
        let _ =
            parse_term(None, Some("complete"), 1).expect_err("explicit completion needs a value");
    });
}
