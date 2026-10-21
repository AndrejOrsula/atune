//! Worker cancellation and finalization ownership under failure.

use super::*;

// ------------------------------------------------------- worker cancellation

/// A hard error stops the other workers instead of letting them run the budget
/// out.
///
/// The `# Errors` section of [`optimize`](Study::optimize) promises the other
/// workers "finish the trial they hold first" — which was aspirational: nothing
/// cancelled them, so a storage fault on the third trial of a 500-trial study
/// still produced 500 evaluations before the error surfaced. For an RL workload
/// (trials measured in minutes to hours) that is the whole point of failing
/// fast.
#[cfg(feature = "system")]
#[test]
fn a_hard_error_stops_the_surviving_workers() {
    const WORKERS: usize = 4;
    const BUDGET: u64 = 500;
    /// Which `create_trial` call faults. Two trials therefore precede it.
    const FAULT_AT: usize = 3;

    let storage = Arc::new(FaultOnce::new(FAULT_AT));
    let evaluations = AtomicUsize::new(0);
    let study = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(BUDGET))
        .parallelism(WORKERS)
        .create(StudyConfig::new("cancelled").with_seed(101))
        .unwrap();

    let err = study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            evaluations.fetch_add(1, Ordering::SeqCst);
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .expect_err("the storage fault must reach the caller");
    assert!(matches!(err, Error::Storage(_)), "got {err:?}");

    let done = evaluations.load(Ordering::SeqCst);
    // Each surviving worker may finish the trial it holds; none may start
    // another. The bound is therefore the worker count, not the budget.
    assert!(
        done <= FAULT_AT - 1 + WORKERS,
        "{done} evaluations after a fault on trial {FAULT_AT}: the survivors were not stopped"
    );
    assert!(
        study.trial_count().unwrap() < usize::try_from(BUDGET).unwrap(),
        "the budget must not have been run out"
    );
}

/// A forged worker with the real trial and epoch cannot replay a terminal
/// outbox and execute its replacement effect.
#[test]
fn wrong_worker_cannot_replay_same_epoch_finalization() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .worker(WorkerId::new(7))
        .create(StudyConfig::new("owner-fenced-finalization"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study.id(), Some(2)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("reservation unexpectedly exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(7),
            10,
        ))
        .unwrap();
    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::replacement(
        0,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(reservation.trial_id()))
            .with_max_trials(Some(2)),
    ));
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("durable failure".into())),
            intent,
        )
        .unwrap();
    let forged = TrialOwnerToken::from_parts(token.trial_id(), WorkerId::new(8), token.epoch());

    assert!(matches!(
        study.finalize_owned(forged, TerminalOutcome::Failed("durable failure".into()),),
        Err(Error::LeaseLost)
    ));
    let record = lifecycle.get_outbox(key).unwrap().unwrap();
    assert_eq!(record.key.worker(), WorkerId::new(7));
    assert_eq!(record.phase, OutboxPhase::Initial);
    assert_eq!(
        storage.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Failed
    );
    assert_eq!(study.trial_count().unwrap(), 1);
}

// ------------------------------------------------------------ lease renewal

/// A study whose single trial runs on `storage`, with a frozen clock.
#[cfg(feature = "system")]
fn hooked_study(storage: &Arc<HookedStorage>, name: &str) -> Study {
    Study::builder()
        .storage(Arc::<HookedStorage>::clone(storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new(name))
        .unwrap()
}

/// A transient, non-`LeaseLost` renewal error in the middle of an objective
/// is retried rather than treated as loss, so the finished objective still
/// commits. Only `LeaseLost` or an expired grace window loses a lease.
#[cfg(feature = "system")]
#[test]
fn a_transient_renewal_error_mid_objective_keeps_the_lease() {
    let hooks = Arc::new(LeaseHooks::default());
    hooks.renew_failures.store(2, Ordering::SeqCst);
    let storage = Arc::new(HookedStorage::new(&hooks));
    let study = hooked_study(&storage, "transient-renewal");

    let mut ctx = study.ask().unwrap().unwrap();
    // Both injected failures and one later renewal happen while the trial is
    // live. Under a loss-on-any-error rule the renewer exits after the first.
    let progress = hooks.wait_until("the renewer to retry or stop", |progress| {
        progress.renewals > 2 || progress.renewer_exited
    });
    assert!(
        !progress.renewer_exited,
        "a transient renewal error stopped lease renewal"
    );
    ctx.report(1, &[0.5]).unwrap();
    study
        .tell(ctx, 1.0.into())
        .expect("a transient renewal error must not discard a finished objective");
    let trial = study.view().unwrap().all().next().unwrap().clone();
    assert_eq!(trial.state, TrialState::Complete);
}

/// The lease renewer is stopped and joined before the fenced terminal commit,
/// so no heartbeat runs against a trial that already left `Running`.
#[cfg(feature = "system")]
#[test]
fn the_trial_renewer_is_joined_before_the_terminal_commit() {
    let hooks = Arc::new(LeaseHooks::default());
    hooks.probe_terminal.store(true, Ordering::SeqCst);
    let storage = Arc::new(HookedStorage::new(&hooks));
    let study = hooked_study(&storage, "renewer-before-terminal");

    let ctx = study.ask().unwrap().unwrap();
    // One renewal installs the exit probe on the renewer thread.
    hooks.wait_until("a first renewal", |progress| progress.renewals > 0);
    study.tell(ctx, 1.0.into()).unwrap();

    let progress = hooks.progress();
    assert!(progress.terminal_started, "the owned terminal path ran");
    assert_eq!(
        progress.renewals_after_terminal, 0,
        "a lease renewal ran after the terminal commit began"
    );
}

// ------------------------------------------------------------ worker panics

/// A sampler that panics on every ask: a library fault outside the objective.
#[cfg(feature = "system")]
#[derive(Debug)]
struct PanickingSampler;

#[cfg(feature = "system")]
impl Sampler for PanickingSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        panic!("injected sampler panic outside the objective")
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    fn reseed(&self, _seed: u64) {}
}

/// A panic escaping a parallel worker outside the objective sets the shared
/// stop flag at that worker's own boundary, so its siblings stop after their
/// current trial instead of when the in-order joins reach it.
#[cfg(feature = "system")]
#[test]
fn a_worker_panic_outside_the_objective_sets_the_stop_flag() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::new(PanickingSampler))
        .create(StudyConfig::new("worker-panic"))
        .unwrap();
    let objective = |_ctx: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) };
    let stop = AtomicBool::new(false);

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        study.run_guarded_worker(&objective, &stop)
    }));

    assert!(
        matches!(&outcome, Ok(Err(Error::Storage(message))) if message.contains("panicked")),
        "the worker boundary turns the panic into a typed error: {outcome:?}"
    );
    assert!(
        stop.load(Ordering::SeqCst),
        "the panicking worker raised the stop flag itself"
    );
}
