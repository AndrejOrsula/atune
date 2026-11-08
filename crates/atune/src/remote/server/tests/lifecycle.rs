#[test]
fn replay_eviction_emits_a_closed_bounded_event() {
    open_remote_event_gates();
    let capture = RemoteEventCapture::default();
    let seen = capture.clone();
    let coordinator = ReplayCoordinator::new_with_limits(1, usize::MAX);
    tracing::subscriber::with_default(capture, || {
        for sequence in 1..=3 {
            let operation = LifecycleOperationId::new(sequence, 1);
            let super::ReplayDecision::Execute(owner) = coordinator
                .decide(
                    operation,
                    sequence.to_be_bytes().to_vec(),
                    LifecycleAttempt::Initial,
                )
                .expect("healthy replay coordinator")
            else {
                panic!("fresh operation must be admitted");
            };
            ReplayCoordinator::finish(owner, WireResult::Ok(Payload::Unit));
        }
    });
    let events = seen.events();
    let evictions: Vec<_> = events
        .iter()
        .filter(|event| event.get("event").map(String::as_str) == Some("replay_eviction"))
        .collect();
    assert_eq!(evictions.len(), 2);
    let eviction = evictions[0];
    assert_eq!(
        eviction.get("reason").map(String::as_str),
        Some("completed_ledger_bound")
    );
    assert!(eviction.contains_key("operation"));
    assert!(eviction.contains_key("entries"));
    assert!(eviction.contains_key("bytes"));
    assert!(eviction.contains_key("message"));
    assert_eq!(
        eviction.keys().map(String::as_str).collect::<Vec<_>>(),
        vec![
            "bytes",
            "entries",
            "event",
            "message",
            "operation",
            "reason"
        ]
    );
    let metric = events
        .iter()
        .find(|event| {
            event.get("metric").map(String::as_str) == Some(Metric::RemoteReplayEviction.name())
        })
        .expect("the replay eviction has a closed metric");
    assert_eq!(metric.get("outcome").map(String::as_str), Some("ok"));
    assert_eq!(metric.get("value").map(String::as_str), Some("1"));
    assert_eq!(
        metric.keys().map(String::as_str).collect::<Vec<_>>(),
        vec!["metric", "operation", "outcome", "value"]
    );
    let metric_operations: Vec<_> = events
        .iter()
        .filter(|event| {
            event.get("metric").map(String::as_str) == Some(Metric::RemoteReplayEviction.name())
        })
        .filter_map(|event| {
            event
                .get("operation")
                .and_then(|value| value.parse::<u64>().ok())
        })
        .collect();
    assert_eq!(metric_operations.len(), 2);
    assert_ne!(
        metric_operations[0], metric_operations[1],
        "same sequence in different client namespaces must not share telemetry"
    );
}

#[derive(Debug)]
struct PanicOnReplayDiagnostic;

impl tracing::Subscriber for PanicOnReplayDiagnostic {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, _event: &tracing::Event<'_>) {
        panic!("replay diagnostic subscriber panic");
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

#[test]
fn replay_diagnostic_panic_cannot_replace_published_outcome() {
    let coordinator = ReplayCoordinator::new_with_limits(1, usize::MAX);
    let first_operation = LifecycleOperationId::new(5, 1);
    let first = match coordinator
        .decide(
            first_operation,
            b"first".to_vec(),
            LifecycleAttempt::Initial,
        )
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("first owner admission failed: {other:?}"),
    };
    ReplayCoordinator::finish(first, WireResult::Ok(Payload::Bool(false)));

    let operation = LifecycleOperationId::new(5, 2);
    let owner = match coordinator
        .decide(operation, b"second".to_vec(), LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("second owner admission failed: {other:?}"),
    };
    let response = WireResult::Ok(Payload::Bool(true));
    let diagnostic_response = response.clone();
    let diagnostic = thread::spawn(move || {
        tracing::subscriber::with_default(PanicOnReplayDiagnostic, || {
            ReplayCoordinator::finish(owner, diagnostic_response);
        });
    });
    assert!(
        diagnostic.join().is_err(),
        "eviction diagnostics should exercise the panic path"
    );
    assert!(matches!(
        coordinator
            .decide(operation, b"second".to_vec(), LifecycleAttempt::Replay)
            .expect("healthy coordinator"),
        super::ReplayDecision::Return(cached)
            if serde_json::to_string(cached.as_ref()).expect("cached outcome encodes")
                == serde_json::to_string(&response).expect("published outcome encodes")
    ));
}

#[test]
fn socket_handlers_emit_replay_eviction_after_the_second_lifecycle_call() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback listener binds");
    let address = listener.local_addr().expect("the listener has an address");
    let backend = Arc::new(MemStorage::new());
    let replay = Arc::new(ReplayCoordinator::new_with_limits(1, usize::MAX));
    let page_sessions =
        PageSessionCache::new_with_limits(51, 1, 1024 * 1024, Duration::from_mins(1));
    let admission = Arc::new(Admission::new_with_capacity(2));
    let capture = RemoteEventCapture::default();
    let server_capture = capture.clone();
    let server_backend = Arc::clone(&backend);
    let server_replay = Arc::clone(&replay);
    let server_pages = Arc::clone(&page_sessions);
    let server_admission = Arc::clone(&admission);
    let handlers = thread::spawn(move || {
        let mut handlers = Vec::new();
        for _ in 0..2 {
            let (stream, _) = listener
                .accept()
                .expect("the client connection is accepted");
            let slot = server_admission
                .try_acquire()
                .expect("the test admits data and control connections");
            let handler_capture = server_capture.clone();
            let handler_backend = Arc::clone(&server_backend);
            let handler_replay = Arc::clone(&server_replay);
            let handler_pages = Arc::clone(&server_pages);
            handlers.push(thread::spawn(move || {
                tracing::subscriber::with_default(handler_capture, || {
                    handle_connection(
                        stream,
                        handler_backend.as_ref(),
                        handler_replay,
                        handler_pages,
                        51,
                        slot,
                    );
                });
            }));
        }
        handlers
    });

    let remote = RemoteStorage::try_new(address).expect("the data connection handshakes");
    let study = remote
        .create_study(StudyConfig::new("socket-replay-eviction"))
        .expect("the study is created");
    let lifecycle = remote
        .trial_lifecycle()
        .expect("the control capability is negotiated");
    for _ in 0..2 {
        assert!(matches!(
            lifecycle
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(4)))
                .expect("the lifecycle call succeeds"),
            ReservationOutcome::Created(_)
        ));
    }
    drop(remote);
    for handler in handlers.join().expect("the accept thread joins") {
        handler.join().expect("the socket handler joins");
    }

    let events = capture.events();
    let evictions: Vec<_> = events
        .iter()
        .filter(|event| event.get("event").map(String::as_str) == Some("replay_eviction"))
        .collect();
    assert_eq!(
        evictions.len(),
        1,
        "the second lifecycle handler call must evict the first replay entry"
    );
    let metrics: Vec<_> = events
        .iter()
        .filter(|event| {
            event.get("metric").map(String::as_str) == Some(Metric::RemoteReplayEviction.name())
        })
        .collect();
    assert_eq!(metrics.len(), 1);
    assert_eq!(metrics[0].get("outcome").map(String::as_str), Some("ok"));
    assert_eq!(metrics[0].get("value").map(String::as_str), Some("1"));
    assert_eq!(
        metrics[0].get("operation"),
        evictions[0].get("operation"),
        "the handler event and closed metric must share the namespaced operation"
    );
}

#[test]
fn a_client_over_the_connection_cap_is_refused_not_hung() {
    let server = embedded(ServeConfig::new().with_max_connections(1));
    let _admitted = RemoteStorage::try_new(server.addr()).expect("the first client is admitted");

    let refused = RemoteStorage::try_new(server.addr()).expect_err("the second is over the cap");

    // Not merely an error: the *typed* refusal, rather than the "server
    // closed during the handshake" a silent close would produce.
    assert!(
        matches!(&refused, Error::Storage(message) if message.contains("connection limit")),
        "a refused client must be told why: {refused:?}"
    );
}

#[test]
fn an_admission_slot_is_released_when_its_connection_ends() {
    let server = embedded(ServeConfig::new().with_max_connections(1));
    let admitted = RemoteStorage::try_new(server.addr()).expect("the first client is admitted");
    let _ = RemoteStorage::try_new(server.addr()).expect_err("the cap is one");

    drop(admitted);

    // The handler learns of the closed socket on its own thread, so the
    // capacity comes back promptly rather than instantly.
    let deadline = Instant::now() + SETTLE;
    let readmitted = loop {
        match RemoteStorage::try_new(server.addr()) {
            Ok(client) => break client,
            Err(err) => {
                assert!(
                    Instant::now() < deadline,
                    "the freed slot was never re-admitted: {err}"
                );
                thread::sleep(Duration::from_millis(10));
            }
        }
    };
    drop(readmitted);
}

#[test]
fn an_admission_slot_is_released_by_a_handler_that_panics() {
    let admission = Arc::new(Admission::new_with_capacity(1));
    let panic_admission = Arc::clone(&admission);

    let outcome = thread::spawn(move || {
        let _slot = panic_admission
            .try_acquire()
            .expect("the only slot is free");
        assert_eq!(panic_admission.in_use(), 1);
        panic!("a handler dies mid-request");
    })
    .join();

    assert!(outcome.is_err(), "the handler panic must unwind its thread");
    assert_eq!(
        admission.in_use(),
        0,
        "a handler that panics must not take its capacity with it"
    );
}

#[test]
fn the_replay_ledger_evicts_its_oldest_entry_rather_than_growing_without_bound() {
    let mut cache = ReplayCache::new_with_limits(2, usize::MAX);
    for sequence in 1..=3 {
        cache.record(
            LifecycleOperationId::new(7, sequence),
            replay_entry(sequence),
        );
    }

    assert_eq!(cache.len(), 2, "the ledger must honour its capacity");
    assert!(
        cache.lookup(&LifecycleOperationId::new(7, 1)).is_none(),
        "the oldest record is the one eviction may afford to lose"
    );
    for sequence in 2..=3 {
        assert!(
            cache
                .lookup(&LifecycleOperationId::new(7, sequence))
                .is_some(),
            "a recent record stays replayable"
        );
    }
}

/// The ledger decides two things, and wire 4 changed the key it decides
/// them with. It used to compare the raw request frame; a replay arrives on
/// a *fresh* connection, whose sequence numbering restarts, so that frame is
/// no longer reproducible and the key is the re-encoded request instead.
/// Both halves of the decision are pinned here, because getting either
/// wrong is silent: a false match returns a stale outcome, and a false
/// mismatch re-runs a mutation that already committed.
#[test]
fn a_replayed_lifecycle_mutation_answers_from_the_ledger_and_a_reused_id_is_refused() {
    let backend = MemStorage::new();
    let study = backend
        .create_study(StudyConfig::new("replay"))
        .expect("a fresh study is creatable");
    let replay = ReplayCoordinator::new_with_limits(4, usize::MAX);
    let page_sessions = PageSessionCache::new_with_limits(1, 4, usize::MAX, Duration::from_mins(5));
    let reserve = |max_trials| Request::Lifecycle {
        envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
            correlation: OperationId::NONE,
            operation_id: LifecycleOperationId::new(1, 1),
            attempt: LifecycleAttempt::Initial,
            request: LifecycleV1Request::ReserveAndCreate {
                study: study.get(),
                max_trials: Some(max_trials),
                template: None,
            },
        }),
    };
    let encoded =
        |result: &WireResult| serde_json::to_string(result).expect("a wire result encodes");

    // The budget is one trial, so a genuine *second execution* could not
    // answer the way the first did — an identical answer is therefore proof
    // the ledger answered rather than the backend.
    let first = dispatch_with_replay(
        &backend,
        true,
        reserve(1),
        ClientRole::Writer,
        &replay,
        &page_sessions,
    );
    let replayed = dispatch_with_replay(
        &backend,
        true,
        reserve(1),
        ClientRole::Writer,
        &replay,
        &page_sessions,
    );
    assert_eq!(
        encoded(&first),
        encoded(&replayed),
        "one operation id and one request must replay a single outcome, not run twice"
    );

    // Same id, different request: the ledger must refuse rather than pick
    // one of the two meanings.
    let reused = dispatch_with_replay(
        &backend,
        true,
        reserve(2),
        ClientRole::Writer,
        &replay,
        &page_sessions,
    );
    assert!(
        matches!(reused, WireResult::Err(WireError::Conflict(_))),
        "a reused operation id carrying a different request must be refused, got {reused:?}"
    );
}

#[test]
fn same_operation_waits_once_while_a_different_operation_executes() {
    let coordinator = Arc::new(ReplayCoordinator::new_with_limits(8, 8 * 1024));
    let first = LifecycleOperationId::new(9, 1);
    let second = LifecycleOperationId::new(9, 2);
    let request = b"same-request".to_vec();
    let owner = match coordinator
        .decide(first, request, LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("first operation must execute, got {other:?}"),
    };
    // Take the waiter branch before completing the owner. The returned
    // handle then blocks independently while an unrelated operation runs.
    let super::ReplayDecision::Wait {
        inflight: waiting,
        shutdown,
        permit,
    } = coordinator
        .decide(first, b"same-request".to_vec(), LifecycleAttempt::Replay)
        .expect("healthy coordinator")
    else {
        panic!("same operation must wait for the owner");
    };
    let waiter = thread::spawn(move || {
        let response = waiting
            .wait_until(Some(Instant::now() + SETTLE), &shutdown)
            .expect("healthy in-flight wait");
        drop(permit);
        response
    });

    let other = match coordinator
        .decide(
            second,
            b"different-request".to_vec(),
            LifecycleAttempt::Initial,
        )
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        decision => panic!("different operation must not wait, got {decision:?}"),
    };
    let response = WireResult::Ok(Payload::Bool(true));
    ReplayCoordinator::finish(other, response.clone());
    ReplayCoordinator::finish(owner, response);
    assert!(matches!(
        waiter.join().expect("waiter joined"),
        WireResult::Ok(_)
    ));
    assert_eq!(coordinator.cache_len().expect("healthy coordinator"), 2);
}

#[derive(Debug)]
struct PanicLifecycle {
    entered: Mutex<Option<mpsc::Sender<()>>>,
    release: Mutex<mpsc::Receiver<()>>,
    calls: std::sync::atomic::AtomicUsize,
}

impl PanicLifecycle {
    fn new(entered: mpsc::Sender<()>, release: mpsc::Receiver<()>) -> Self {
        Self {
            entered: Mutex::new(Some(entered)),
            release: Mutex::new(release),
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl TrialLifecycleStorage for PanicLifecycle {
    fn reserve_and_create_if_budget(
        &self,
        _request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if call == 0 {
            let sender = self.entered.lock().expect("test mutex is healthy").take();
            if let Some(sender) = sender {
                sender.send(()).expect("panic backend barrier remains live");
            }
            self.release
                .lock()
                .expect("test mutex is healthy")
                .recv()
                .expect("panic backend release remains live");
            panic!("the lifecycle backend panicked after entering the operation");
        }
        Ok(ReservationOutcome::Exhausted)
    }

    fn abandon(&self, _request: AbandonRequest) -> Result<bool> {
        Err(Error::Unsupported("panic test lifecycle".to_owned()))
    }

    fn observe(&self, _trial: TrialId) -> Result<atune_core::storage::LeaseObservation> {
        Err(Error::Unsupported("panic test lifecycle".to_owned()))
    }

    fn claim(&self, _request: ClaimRequest) -> Result<TrialOwnerToken> {
        Err(Error::Unsupported("panic test lifecycle".to_owned()))
    }

    fn renew(&self, _request: RenewRequest) -> Result<atune_core::storage::LeaseObservation> {
        Err(Error::Unsupported("panic test lifecycle".to_owned()))
    }

    fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
        Err(Error::Unsupported("panic test lifecycle".to_owned()))
    }

    fn fenced_mutate(&self, _request: FencedMutationRequest) -> Result<()> {
        Err(Error::Unsupported("panic test lifecycle".to_owned()))
    }

    fn terminal(&self, _request: TerminalRequest) -> Result<()> {
        Err(Error::Unsupported("panic test lifecycle".to_owned()))
    }
}

#[derive(Debug)]
struct PanicStorage {
    inner: MemStorage,
    lifecycle: PanicLifecycle,
}

impl PanicStorage {
    fn new(entered: mpsc::Sender<()>, release: mpsc::Receiver<()>) -> Self {
        Self {
            inner: MemStorage::new(),
            lifecycle: PanicLifecycle::new(entered, release),
        }
    }
}

impl Storage for PanicStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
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
        batch: &[(String, Distribution, atune_core::space::ParamValue)],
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

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(&self.lifecycle)
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end scenario, read top to bottom"
)]
fn a_panicking_lifecycle_wakes_waiters_without_reexecuting_or_deadlocking() {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let backend = Arc::new(PanicStorage::new(entered_tx, release_rx));
    let coordinator = Arc::new(ReplayCoordinator::new_with_limits(8, 8 * 1024));
    let page_sessions = PageSessionCache::new_with_limits(1, 8, 8 * 1024, Duration::from_mins(5));
    let request = |sequence| Request::Lifecycle {
        envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
            correlation: OperationId::NONE,
            operation_id: LifecycleOperationId::new(7, sequence),
            attempt: LifecycleAttempt::Initial,
            request: LifecycleV1Request::ReserveAndCreate {
                study: 1,
                max_trials: Some(1),
                template: None,
            },
        }),
    };

    let owner_backend = Arc::clone(&backend);
    let owner_coordinator = Arc::clone(&coordinator);
    let owner_pages = Arc::clone(&page_sessions);
    let owner = thread::spawn(move || {
        dispatch_with_replay(
            owner_backend.as_ref(),
            true,
            request(1),
            ClientRole::Writer,
            owner_coordinator.as_ref(),
            owner_pages.as_ref(),
        )
    });
    entered_rx
        .recv_timeout(SETTLE)
        .expect("the owner must reach the panicking backend barrier");

    let waiter_backend = Arc::clone(&backend);
    let waiter_coordinator = Arc::clone(&coordinator);
    let waiter_pages = Arc::clone(&page_sessions);
    let waiter = thread::spawn(move || {
        let mut retry = request(1);
        if let Request::Lifecycle { envelope } = &mut retry {
            let LifecycleRequestEnvelope::LifecycleV1(envelope) = envelope;
            envelope.attempt = LifecycleAttempt::Replay;
        }
        dispatch_with_replay(
            waiter_backend.as_ref(),
            true,
            retry,
            ClientRole::Writer,
            waiter_coordinator.as_ref(),
            waiter_pages.as_ref(),
        )
    });

    let different_backend = Arc::clone(&backend);
    let different_coordinator = Arc::clone(&coordinator);
    let different_pages = Arc::clone(&page_sessions);
    let different = thread::spawn(move || {
        dispatch_with_replay(
            different_backend.as_ref(),
            true,
            request(2),
            ClientRole::Writer,
            different_coordinator.as_ref(),
            different_pages.as_ref(),
        )
    });
    let different_result = different
        .join()
        .expect("a different operation must not inherit the panic");
    assert!(matches!(
        different_result,
        WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
            LifecycleV1Response::Reservation(wire::LifecycleReservationOutcomeRepr::Exhausted)
        )))
    ));

    release_tx.send(()).expect("the owner remains blocked");
    let owner_result = owner.join();
    let waiter_result = waiter
        .join()
        .expect("the same-operation waiter must be woken");
    assert!(
        owner_result.is_err(),
        "backend panic must unwind at the worker boundary"
    );

    let replay = dispatch_with_replay(
        backend.as_ref(),
        true,
        request(1),
        ClientRole::Writer,
        coordinator.as_ref(),
        page_sessions.as_ref(),
    );
    assert_eq!(
        serde_json::to_string(&replay).expect("replay result encodes"),
        serde_json::to_string(&waiter_result).expect("waiter result encodes")
    );
    assert!(matches!(
        waiter_result,
        WireResult::Err(WireError::Storage(message))
            if message.starts_with("remote outcome uncertain; it may have committed, so do not retry blindly: ")
    ));
    assert_eq!(
        backend
            .lifecycle
            .calls
            .load(std::sync::atomic::Ordering::SeqCst),
        2,
        "the replay and waiter must not execute the backend again"
    );
}

#[test]
fn a_single_snapshot_state_over_page_budget_is_typed_before_response_write() {
    let backend = MemStorage::new();
    let study = backend
        .create_study(StudyConfig::new("oversized-snapshot-state"))
        .expect("the study is created");
    backend
        .put_state(
            Scope::Study(study),
            StateBlob::new("test", 1, serde_json::Value::String("x".repeat(64 * 1024))),
        )
        .expect("the state is stored");
    let sessions =
        PageSessionCache::new_with_limits(1, 8, 16 * 1024 * 1024, Duration::from_mins(5));
    let request = SnapshotRequestRepr {
        study,
        cursor: Cursor::BEGIN,
        scopes: vec![Scope::Study(study)],
        trial_state_kinds: Vec::new(),
        named_prefixes: Vec::new(),
        include_trial_scopes: false,
        include_outbox: false,
    };
    let error = page_snapshot(
        &backend,
        &sessions,
        &request,
        PageLimit {
            max_bytes: 64 * 1024,
            ..PageLimit::default()
        },
        None,
    )
    .expect_err("an oversized first state entry must fail before framing");
    assert!(
        matches!(&error, Error::Storage(message) if message.contains("page budget")),
        "expected a typed page-budget error, got {error:?}"
    );
}

#[test]
fn a_single_snapshot_outbox_over_page_budget_is_typed_on_its_first_page() {
    let backend = MemStorage::new();
    let study = backend
        .create_study(StudyConfig::new("oversized-snapshot-outbox"))
        .expect("the study is created");
    let lifecycle = backend
        .trial_lifecycle()
        .expect("the memory backend has lifecycle support");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .expect("the reservation is created")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("the test budget must admit one trial"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            atune_core::id::WorkerId::new(1),
            10,
        ))
        .expect("the reservation is claimed");
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("test".to_owned())),
            FinalizationIntent::new().with_sampler_state(StateBlob::new(
                "test",
                1,
                serde_json::Value::String("x".repeat(64 * 1024)),
            )),
        )
        .expect("the terminal outbox is stored");

    let sessions =
        PageSessionCache::new_with_limits(1, 8, 16 * 1024 * 1024, Duration::from_mins(5));
    let request = SnapshotRequestRepr {
        study,
        cursor: Cursor::BEGIN,
        scopes: Vec::new(),
        trial_state_kinds: Vec::new(),
        named_prefixes: Vec::new(),
        include_trial_scopes: false,
        include_outbox: true,
    };
    let limit = PageLimit {
        max_bytes: 64 * 1024,
        ..PageLimit::default()
    };
    let first = page_snapshot(&backend, &sessions, &request, limit, None)
        .expect("the first page can carry the small trial delta");
    let token = match first {
        Payload::Snapshot(page) => page
            .session
            .expect("the oversized outbox remains for a following page"),
        other => panic!("expected snapshot page, got {other:?}"),
    };
    let error = page_snapshot(&backend, &sessions, &request, limit, Some(token))
        .expect_err("the outbox must be rejected when it is first in a page");
    assert!(
        matches!(&error, Error::Storage(message) if message.contains("page budget")),
        "expected a typed page-budget error, got {error:?}"
    );
}

#[test]
fn terminal_and_stale_intents_preserve_duplicate_ids_for_core_conflict() {
    let backend = MemStorage::new();
    let study = backend
        .create_study(StudyConfig::new("duplicate-intent"))
        .expect("the study is created");
    let lifecycle = backend
        .trial_lifecycle()
        .expect("the memory backend has lifecycle support");
    let reserve = |worker| {
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(8)))
            .expect("the reservation is created")
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("the test budget must admit a trial"),
        };
        lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                atune_core::id::WorkerId::new(worker),
                10,
            ))
            .expect("the reservation is claimed")
    };
    let source = reserve(1);
    let target = reserve(2);
    lifecycle
        .fenced_mutate(FencedMutationRequest::new(target, FencedMutation::Pause))
        .expect("the effect target is paused");
    let duplicate_intent = || {
        FinalizationIntent::new()
            .with_effect(OutboxEffectIntent::new_with_resume(7, target.trial_id()))
            .with_effect(OutboxEffectIntent::new_with_resume(7, target.trial_id()))
    };

    let terminal_request = LifecycleV1Request::try_from((
        TerminalRequest::new(source, TerminalOutcome::Failed("duplicate".to_owned())),
        duplicate_intent(),
    )).unwrap();
    let terminal_error = execute_lifecycle(
        &backend,
        LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
            operation_id: LifecycleOperationId::new(88, 1),
            attempt: LifecycleAttempt::Initial,
            correlation: OperationId::NONE,
            request: terminal_request,
        }),
    )
    .expect_err("the core planner must reject duplicate terminal effects");
    assert!(matches!(
        &terminal_error,
        Error::Conflict(message) if message == "outbox effect id 7 is duplicated"
    ));

    let observation = lifecycle
        .observe(source.trial_id())
        .expect("the owner is observed");
    let stale_request = LifecycleV1Request::from(
        FailStaleRequest::new(observation, u64::MAX, 0, "duplicate")
            .with_intent(duplicate_intent()),
    );
    let stale_error = execute_lifecycle(
        &backend,
        LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
            operation_id: LifecycleOperationId::new(88, 2),
            attempt: LifecycleAttempt::Initial,
            correlation: OperationId::NONE,
            request: stale_request,
        }),
    )
    .expect_err("the core planner must reject duplicate stale effects");
    assert!(matches!(
        &stale_error,
        Error::Conflict(message) if message == "outbox effect id 7 is duplicated"
    ));
}

#[test]
fn passed_and_done_advance_payloads_keep_planner_noop_semantics() {
    let backend = MemStorage::new();
    let study = backend
        .create_study(StudyConfig::new("advance-noop"))
        .expect("the study is created");
    let lifecycle = backend
        .trial_lifecycle()
        .expect("the memory backend has lifecycle support");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .expect("the reservation is created")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("the test budget must admit a trial"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            atune_core::id::WorkerId::new(1),
            10,
        ))
        .expect("the reservation is claimed");
    let key = OutboxKey::from_token(token);
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("done".to_owned())),
            FinalizationIntent::new(),
        )
        .expect("the terminal outbox is stored");
    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial))
            .expect("the sampler phase advances"),
        OutboxPhase::Sampler
    );

    let duplicate = OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_effects([
        OutboxEffectIntent::new_with_resume(7, TrialId::new(9_999)),
        OutboxEffectIntent::new_with_resume(7, TrialId::new(9_999)),
    ]);
    let duplicate_phase = execute_advance_request(&backend, duplicate.into());
    assert_eq!(
        duplicate_phase,
        LifecycleOutboxPhaseRepr::Sampler,
        "passed phases ignore duplicate payloads before validation"
    );
    let conflicting = OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_effects([
        OutboxEffectIntent::new_with_resume(7, TrialId::new(9_999)),
        OutboxEffectIntent::new_with_replacement(
            7,
            ReplacementSpec::new(TrialTemplate::default(), 0, None),
        ),
    ]);
    let conflicting_phase = execute_advance_request(&backend, conflicting.into());
    assert_eq!(
        conflicting_phase,
        LifecycleOutboxPhaseRepr::Sampler,
        "passed phases ignore conflicting payloads before validation"
    );

    for phase in [
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, phase))
            .expect("the empty outbox reaches done");
    }
    let duplicate_done = OutboxAdvanceRequest::new(key, OutboxPhase::Done).with_effects([
        OutboxEffectIntent::new_with_resume(8, TrialId::new(9_998)),
        OutboxEffectIntent::new_with_resume(8, TrialId::new(9_998)),
    ]);
    assert_eq!(
        execute_advance_request(&backend, duplicate_done.into()),
        LifecycleOutboxPhaseRepr::Done,
        "done phases ignore duplicate payloads before validation"
    );
    let conflicting_done = OutboxAdvanceRequest::new(key, OutboxPhase::Done).with_effects([
        OutboxEffectIntent::new_with_resume(8, TrialId::new(9_998)),
        OutboxEffectIntent::new_with_replacement(
            8,
            ReplacementSpec::new(TrialTemplate::default(), 0, None),
        ),
    ]);
    assert_eq!(
        execute_advance_request(&backend, conflicting_done.into()),
        LifecycleOutboxPhaseRepr::Done,
        "done phases ignore conflicting payloads before validation"
    );
}

fn execute_advance_request(
    backend: &MemStorage,
    request: LifecycleV1Request,
) -> LifecycleOutboxPhaseRepr {
    let response = execute_lifecycle(
        backend,
        LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
            operation_id: LifecycleOperationId::new(89, 1),
            attempt: LifecycleAttempt::Initial,
            correlation: OperationId::NONE,
            request,
        }),
    )
    .expect("a passed phase must be a no-op");
    let LifecycleResponseEnvelope::LifecycleV1(LifecycleV1Response::OutboxPhase(phase)) = response
    else {
        panic!("expected an outbox phase response");
    };
    phase
}

#[test]
fn replay_cache_bytes_and_page_sessions_stay_bounded_and_expire() {
    let mut cache = ReplayCache::new_with_limits(2, 128);
    cache.record(
        LifecycleOperationId::new(1, 1),
        ReplayEntry::new(b"one".to_vec(), WireResult::Ok(Payload::Unit)),
    );
    cache.record(
        LifecycleOperationId::new(1, 2),
        ReplayEntry::new(b"two".to_vec(), WireResult::Ok(Payload::Unit)),
    );
    assert!(cache.bytes() <= 128);
    assert_eq!(cache.len(), 2);
    cache.record(
        LifecycleOperationId::new(1, 3),
        ReplayEntry::new(vec![b'x'; 256], WireResult::Ok(Payload::Unit)),
    );
    assert_eq!(
        cache.len(),
        2,
        "an oversize result must not enter the ledger"
    );

    let trial = FrozenTrial::new(
        TrialId::new(1),
        atune_core::id::TrialNumber::new(1),
        StudyId::new(1),
        0,
    );
    let sessions = PageSessionCache::new_with_limits(42, 1, 64, Duration::from_mins(1));
    let first = sessions
        .insert(
            PageSessionData::Trial {
                trial: trial.clone(),
                limit: PageLimit::default(),
            },
            32,
        )
        .expect("first session fits");
    let second = sessions
        .insert(
            PageSessionData::Trial {
                trial,
                limit: PageLimit::default(),
            },
            32,
        )
        .expect("second session fits");
    assert_eq!(sessions.len().expect("healthy page session cache"), 1);
    assert_eq!(sessions.bytes().expect("healthy page session cache"), 32);
    assert!(matches!(
        sessions.borrow(first),
        Err(Error::Storage(message)) if message.contains("expired or was evicted")
    ));
    assert!(matches!(
        sessions.borrow(super::PageToken::new(43, second.sequence)),
        Err(Error::Storage(message)) if message.contains("another server incarnation")
    ));
    sessions
        .borrow(second)
        .expect("current page session token must still be valid");

    let expiring = PageSessionCache::new_with_limits(42, 1, 64, Duration::ZERO);
    let token = expiring
        .insert(
            PageSessionData::Trial {
                trial: FrozenTrial::new(
                    TrialId::new(2),
                    atune_core::id::TrialNumber::new(2),
                    StudyId::new(1),
                    0,
                ),
                limit: PageLimit::default(),
            },
            16,
        )
        .expect("expiring session fits");
    assert!(matches!(
        expiring.borrow(token),
        Err(Error::Storage(message)) if message.contains("expired or was evicted")
    ));
    assert!(matches!(
        expiring.insert(
            PageSessionData::Trial {
                trial: FrozenTrial::new(
                    TrialId::new(3),
                    atune_core::id::TrialNumber::new(3),
                    StudyId::new(1),
                    0,
                ),
                limit: PageLimit::default(),
            },
            65,
        ),
        Err(Error::Storage(message)) if message.contains("exceeds")
    ));
}

#[test]
fn borrowed_page_session_keeps_bytes_until_the_last_lease_drops() {
    let sessions = PageSessionCache::new_with_limits(42, 1, 64, Duration::from_mins(1));
    let (token, lease) = sessions
        .insert_borrowed(
            PageSessionData::Trial {
                trial: FrozenTrial::new(
                    TrialId::new(1),
                    atune_core::id::TrialNumber::new(1),
                    StudyId::new(1),
                    0,
                ),
                limit: PageLimit::default(),
            },
            32,
        )
        .expect("the first session fits");
    assert_eq!(sessions.bytes().expect("healthy page session cache"), 32);
    assert!(matches!(
        sessions.insert(
            PageSessionData::Trial {
                trial: FrozenTrial::new(
                    TrialId::new(2),
                    atune_core::id::TrialNumber::new(2),
                    StudyId::new(1),
                    0,
                ),
                limit: PageLimit::default(),
            },
            32,
        ),
        Err(Error::Backpressure(message)) if message.contains("all capacity is borrowed")
    ));
    sessions.remove(token).expect("healthy page session cache");
    assert_eq!(
        sessions.bytes().expect("healthy page session cache"),
        32,
        "logical eviction must retain the charge while the page is encoding"
    );
    drop(lease);
    assert_eq!(
        sessions.bytes().expect("healthy page session cache"),
        0,
        "the final borrower releases the charge"
    );
}

#[test]
fn expiring_a_borrowed_page_session_is_logical_until_release() {
    let sessions = PageSessionCache::new_with_limits(42, 1, 64, Duration::ZERO);
    let (token, lease) = sessions
        .insert_borrowed(
            PageSessionData::Trial {
                trial: FrozenTrial::new(
                    TrialId::new(1),
                    atune_core::id::TrialNumber::new(1),
                    StudyId::new(1),
                    0,
                ),
                limit: PageLimit::default(),
            },
            32,
        )
        .expect("the session fits");
    assert!(matches!(
        sessions.borrow(token),
        Err(Error::Storage(message)) if message.contains("expired or was evicted")
    ));
    assert_eq!(sessions.bytes().expect("healthy page session cache"), 32);
    drop(lease);
    assert_eq!(sessions.bytes().expect("healthy page session cache"), 0);
}

#[test]
fn atomic_import_sessions_are_connection_owned_and_released_on_disconnect() {
    let sessions = ImportSessionCache::new_with_limits(42, 1, 1024, Duration::from_mins(1));
    let token = sessions
        .begin_for_owner(7, 0, 0)
        .expect("the first import session fits");
    assert!(matches!(
        sessions.take_for_owner(8, token),
        Err(Error::Conflict(message))
            if message.contains("another connection")
    ));
    assert!(matches!(
        sessions.begin_for_owner(8, 0, 0),
        Err(Error::Backpressure(message))
            if message.contains("staging session capacity is full")
    ));

    sessions
        .abort_owner(7)
        .expect("healthy import session cache");
    sessions
        .begin_for_owner(8, 0, 0)
        .expect("a new owner must begin after the prior owner aborts");
}

#[test]
fn duplicate_waiter_timeout_is_ambiguous_and_releases_its_permit() {
    const WAIT: Duration = Duration::from_millis(20);
    let coordinator = ReplayCoordinator::new_with_all_limits(8, 8 * 1024, 1, 1, 8, WAIT);
    let operation = LifecycleOperationId::new(91, 1);
    let owner = match coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("owner admission failed: {other:?}"),
    };
    let started = Instant::now();
    let super::ReplayDecision::Wait {
        inflight,
        shutdown,
        permit,
    } = coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Replay)
        .expect("healthy coordinator")
    else {
        panic!("the duplicate must become a bounded waiter");
    };
    let response = inflight
        .wait_until(permit.deadline, &shutdown)
        .expect("healthy in-flight wait");
    let waited = started.elapsed();
    drop(permit);
    // Lower bound only: a loaded host may wake the waiter late, but an
    // ambiguous answer before the configured wait would be a defect.
    assert!(
        waited >= WAIT,
        "the waiter answered after {waited:?}, before its {WAIT:?} timeout"
    );
    assert!(matches!(
        response,
        WireResult::Err(WireError::ReplayUnavailable(message))
            if message.contains("outcome is unknown")
    ));
    {
        let state = coordinator.state.lock().expect("healthy coordinator");
        assert_eq!(state.owners, 1);
        assert_eq!(state.waiters, 0);
    }
    ReplayCoordinator::finish(owner, WireResult::Ok(Payload::Unit));
}

#[test]
fn an_unrepresentable_waiter_timeout_waits_for_the_owner() {
    const OWNER_DELAY: Duration = Duration::from_millis(50);
    // `Duration::MAX` overflows every `Instant`; the waiter must wait for
    // the owner rather than treat the overflow as an expired deadline.
    let coordinator = ReplayCoordinator::new_with_all_limits(8, 8 * 1024, 1, 1, 8, Duration::MAX);
    let operation = LifecycleOperationId::new(92, 1);
    let owner = match coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("owner admission failed: {other:?}"),
    };
    let super::ReplayDecision::Wait {
        inflight,
        shutdown,
        permit,
    } = coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Replay)
        .expect("healthy coordinator")
    else {
        panic!("the duplicate must become a waiter");
    };
    assert_eq!(permit.deadline, None);
    let (entered_tx, entered_rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let entered = Instant::now();
        entered_tx.send(()).expect("the test thread listens");
        let response = inflight
            .wait_until(permit.deadline, &shutdown)
            .expect("healthy in-flight wait");
        drop(permit);
        (response, entered.elapsed())
    });
    // The owner finishes only after the waiter has begun; a buggy expired
    // deadline returns at once instead of waiting for it.
    entered_rx.recv().expect("the waiter starts");
    thread::sleep(OWNER_DELAY);
    ReplayCoordinator::finish(owner, WireResult::Ok(Payload::Unit));
    let (response, elapsed) = waiter.join().expect("waiter joined");
    assert!(
        matches!(response, WireResult::Ok(Payload::Unit)),
        "the waiter must receive the owner's outcome, got {response:?}"
    );
    assert!(
        elapsed >= OWNER_DELAY,
        "the waiter returned after {elapsed:?}, before the owner finished"
    );
}

#[test]
fn owner_drop_wakes_waiters_and_same_operation_never_reexecutes() {
    let coordinator =
        ReplayCoordinator::new_with_all_limits(8, 8 * 1024, 1, 1, 8, Duration::from_secs(1));
    let operation = LifecycleOperationId::new(92, 1);
    let owner = match coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("owner admission failed: {other:?}"),
    };
    let super::ReplayDecision::Wait {
        inflight,
        shutdown,
        permit,
    } = coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Replay)
        .expect("healthy coordinator")
    else {
        panic!("the duplicate must wait");
    };
    let waiter = thread::spawn(move || {
        let response = inflight
            .wait_until(permit.deadline, &shutdown)
            .expect("healthy in-flight wait");
        drop(permit);
        response
    });
    drop(owner);
    let response = waiter.join().expect("waiter joined");
    assert!(matches!(
        response,
        WireResult::Err(WireError::Storage(message))
            if message.starts_with("remote outcome uncertain; it may have committed")
    ));
    let replay = coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Initial)
        .expect("healthy coordinator");
    assert!(matches!(
        replay,
        super::ReplayDecision::Return(response)
            if matches!(response.as_ref(), WireResult::Err(WireError::Storage(message))
                if message.starts_with("remote outcome uncertain; it may have committed"))
    ));
    let state = coordinator.state.lock().expect("test mutex is healthy");
    assert_eq!(state.owners, 0);
    assert_eq!(state.waiters, 0);
}

#[test]
fn lifecycle_owner_and_waiter_admission_are_backpressured_separately() {
    let coordinator =
        ReplayCoordinator::new_with_all_limits(8, 8 * 1024, 1, 1, 8, Duration::from_secs(1));
    let first = LifecycleOperationId::new(93, 1);
    let owner = match coordinator
        .decide(first, b"first".to_vec(), LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("first owner admission failed: {other:?}"),
    };
    let second = coordinator
        .decide(
            LifecycleOperationId::new(93, 2),
            b"second".to_vec(),
            LifecycleAttempt::Initial,
        )
        .expect("healthy coordinator");
    assert!(matches!(
        second,
        super::ReplayDecision::Return(response)
            if matches!(response.as_ref(), WireResult::Err(WireError::Storage(message))
                if message.starts_with("remote backpressure:"))
    ));
    let super::ReplayDecision::Wait {
        inflight,
        shutdown: _,
        permit,
    } = coordinator
        .decide(first, b"first".to_vec(), LifecycleAttempt::Replay)
        .expect("healthy coordinator")
    else {
        panic!("the first duplicate must consume the waiter slot");
    };
    let second_waiter = coordinator
        .decide(first, b"first".to_vec(), LifecycleAttempt::Replay)
        .expect("healthy coordinator");
    assert!(matches!(
        second_waiter,
        super::ReplayDecision::Return(response)
            if matches!(response.as_ref(), WireResult::Err(WireError::Storage(message))
                if message.starts_with("remote backpressure:"))
    ));
    drop(permit);
    drop(inflight);
    ReplayCoordinator::finish(owner, WireResult::Ok(Payload::Unit));
}

#[test]
fn a_replay_miss_is_unavailable_and_never_becomes_a_new_execution() {
    let coordinator = ReplayCoordinator::new_with_limits(1, 128);
    let operation = LifecycleOperationId::new(17, 1);
    let request = b"first".to_vec();
    let owner = match coordinator
        .decide(operation, request.clone(), LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("initial operation must execute, got {other:?}"),
    };
    ReplayCoordinator::finish(owner, WireResult::Ok(Payload::Unit));

    // Force the completed result out of the bounded ledger. A replay is
    // explicitly marked as such and must fail closed rather than invoke
    // the backend a second time.
    let other_operation = LifecycleOperationId::new(17, 2);
    let other_request = b"second".to_vec();
    let other_owner = match coordinator
        .decide(other_operation, other_request, LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("second operation must execute, got {other:?}"),
    };
    ReplayCoordinator::finish(other_owner, WireResult::Ok(Payload::Unit));

    let replay = coordinator
        .decide(operation, request, LifecycleAttempt::Replay)
        .expect("healthy coordinator");
    assert!(matches!(
        replay,
        super::ReplayDecision::Return(response)
            if matches!(response.as_ref(), WireResult::Err(WireError::ReplayUnavailable(_)))
    ));
}

#[test]
fn an_evicted_replay_does_not_reexecute_the_lifecycle_backend() {
    let backend = MemStorage::new();
    let study = backend
        .create_study(StudyConfig::new("evicted-replay"))
        .expect("a fresh study is creatable");
    let coordinator = ReplayCoordinator::new_with_limits(1, usize::MAX);
    let page_sessions = PageSessionCache::new_with_limits(1, 4, usize::MAX, Duration::from_mins(5));
    let request = |operation_id, attempt, max_trials| Request::Lifecycle {
        envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
            correlation: OperationId::NONE,
            operation_id,
            attempt,
            request: LifecycleV1Request::ReserveAndCreate {
                study: study.get(),
                max_trials: Some(max_trials),
                template: None,
            },
        }),
    };

    let first_operation = LifecycleOperationId::new(22, 1);
    let first = dispatch_with_replay(
        &backend,
        true,
        request(first_operation, LifecycleAttempt::Initial, 1),
        ClientRole::Writer,
        &coordinator,
        &page_sessions,
    );
    assert!(matches!(first, WireResult::Ok(_)));

    // A second completed operation evicts the first from the bounded
    // ledger. It is exhausted by the first reservation, so no trial can
    // appear later merely because the replay was mishandled.
    let second = dispatch_with_replay(
        &backend,
        true,
        request(
            LifecycleOperationId::new(22, 2),
            LifecycleAttempt::Initial,
            1,
        ),
        ClientRole::Writer,
        &coordinator,
        &page_sessions,
    );
    assert!(matches!(second, WireResult::Ok(_)));

    let replay = dispatch_with_replay(
        &backend,
        true,
        request(first_operation, LifecycleAttempt::Replay, 1),
        ClientRole::Writer,
        &coordinator,
        &page_sessions,
    );
    assert!(matches!(
        replay,
        WireResult::Err(WireError::ReplayUnavailable(_))
    ));
    let (deltas, _) = backend
        .sync(study, Cursor::BEGIN)
        .expect("the backend remains readable");
    assert_eq!(
        deltas.len(),
        1,
        "a replay miss must never create a duplicate"
    );
}

#[test]
fn a_zero_bound_is_raised_to_one_rather_than_serving_nobody() {
    let config = ServeConfig::new()
        .with_max_connections(0)
        .with_max_replay_entries(0);
    assert_eq!(config.max_connections(), 1);
    assert_eq!(config.max_replay_entries(), 1);
}

#[test]
fn the_default_policy_serves_every_client_the_uncapped_loop_did() {
    let config = ServeConfig::default();
    assert_eq!(config.max_connections(), DEFAULT_MAX_CONNECTIONS);
    assert_eq!(config.max_replay_entries(), DEFAULT_MAX_REPLAY_ENTRIES);

    // The widest coverage this protocol has ever had drives six concurrent
    // clients; under the default policy none of them may learn that a cap
    // exists at all.
    let server = embedded(config);
    let clients: Vec<RemoteStorage> = (0..8)
        .map(|_| RemoteStorage::try_new(server.addr()).expect("a client under the cap connects"))
        .collect();
    for client in &clients {
        client
            .create_study(StudyConfig::new("default-policy"))
            .expect("an admitted client is served");
    }
}

#[test]
fn poisoned_replay_state_returns_outcome_uncertain_and_owner_drop_still_wakes_waiters() {
    let coordinator = ReplayCoordinator::new_with_all_limits(8, 8 * 1024, 1, 1, 8, Duration::MAX);
    let operation = LifecycleOperationId::new(94, 1);
    let owner = match coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("owner admission failed: {other:?}"),
    };
    let super::ReplayDecision::Wait {
        inflight,
        shutdown,
        permit,
    } = coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Replay)
        .expect("healthy coordinator")
    else {
        panic!("duplicate must wait");
    };
    let waiter = thread::spawn(move || {
        let result = inflight.wait_until(permit.deadline, &shutdown);
        drop(permit);
        result
    });

    let state = Arc::clone(&coordinator.state);
    assert!(
        thread::spawn(move || {
            let _guard = state.lock().expect("state is initially healthy");
            panic!("poison replay state");
        })
        .join()
        .is_err()
    );
    assert!(matches!(
        coordinator.decide(operation, b"request".to_vec(), LifecycleAttempt::Replay),
        Err(WireError::Storage(message))
            if message.starts_with("remote outcome uncertain; it may have committed")
    ));

    drop(owner);
    assert!(matches!(
        waiter.join().expect("waiter joins"),
        Ok(WireResult::Err(WireError::Storage(message)))
            if message.starts_with("remote outcome uncertain; it may have committed")
    ));
}

#[test]
fn poisoned_replay_shutdown_signal_releases_duration_max_waiter() {
    let coordinator = ReplayCoordinator::new_with_all_limits(8, 8 * 1024, 1, 1, 8, Duration::MAX);
    let operation = LifecycleOperationId::new(94, 2);
    let owner = match coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Initial)
        .expect("healthy coordinator")
    {
        super::ReplayDecision::Execute(owner) => owner,
        other => panic!("owner admission failed: {other:?}"),
    };
    let super::ReplayDecision::Wait {
        inflight,
        shutdown,
        permit,
    } = coordinator
        .decide(operation, b"request".to_vec(), LifecycleAttempt::Replay)
        .expect("healthy coordinator")
    else {
        panic!("duplicate must wait");
    };
    assert_eq!(permit.deadline, None);
    let (started_tx, started_rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        started_tx.send(()).expect("test receives waiter start");
        let result = inflight.wait_until(permit.deadline, &shutdown);
        drop(permit);
        result
    });
    started_rx.recv().expect("waiter starts");

    let state = Arc::clone(&coordinator.state);
    assert!(
        thread::spawn(move || {
            let _guard = state.lock().expect("state is initially healthy");
            panic!("poison replay state");
        })
        .join()
        .is_err()
    );
    assert!(matches!(
        coordinator.shutdown(),
        Err(WireError::Storage(message))
            if message.starts_with("remote outcome uncertain; it may have committed")
    ));
    assert!(matches!(
        waiter.join().expect("waiter joins"),
        Ok(WireResult::Err(WireError::Storage(message)))
            if message.starts_with("remote outcome uncertain; it may have committed")
    ));
    drop(owner);
}

#[test]
fn poisoned_inflight_result_and_condvar_wait_return_outcome_uncertain() {
    let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let poisoned_result = Arc::new(crate::remote::server::replay::InFlight::new(
        b"result-lock".to_vec(),
    ));
    assert!(
        thread::spawn({
            let poisoned_result = Arc::clone(&poisoned_result);
            move || {
                let _guard = poisoned_result
                    .result
                    .lock()
                    .expect("result is initially healthy");
                panic!("poison in-flight result");
            }
        })
        .join()
        .is_err()
    );
    assert!(matches!(
        poisoned_result.wait_until(None, &shutdown),
        Err(WireError::Storage(message))
            if message.starts_with("remote outcome uncertain; it may have committed")
    ));

    let inflight = Arc::new(crate::remote::server::replay::InFlight::new(
        b"condvar".to_vec(),
    ));
    let waiter_inflight = Arc::clone(&inflight);
    let waiter_shutdown = Arc::clone(&shutdown);
    let (wait_started_tx, wait_started_rx) = mpsc::sync_channel(0);
    let waiter = thread::spawn(move || {
        waiter_inflight.wait_until_with_signal(None, &waiter_shutdown, &wait_started_tx)
    });
    let wait_started = wait_started_rx.recv_timeout(Duration::from_secs(5)).is_ok();
    drop(wait_started_rx);
    if !wait_started {
        inflight.finish(WireResult::Ok(Payload::Unit));
        let _ = waiter
            .join()
            .expect("waiter joins after bounded signal timeout");
        panic!("condvar waiter did not reach its wait within 5 seconds");
    }
    let poison_target = Arc::clone(&inflight);
    assert!(
        thread::spawn(move || {
            let _guard = poison_target
                .result
                .lock()
                .expect("result is healthy until the poisoner acquires it");
            panic!("poison while condvar waiter sleeps");
        })
        .join()
        .is_err()
    );
    inflight.finish(WireResult::Ok(Payload::Unit));
    assert!(matches!(
        waiter.join().expect("condvar waiter joins"),
        Err(WireError::Storage(message))
            if message.starts_with("remote outcome uncertain; it may have committed")
    ));
}
