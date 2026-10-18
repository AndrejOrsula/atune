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
