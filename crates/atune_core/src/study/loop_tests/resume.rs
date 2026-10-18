//! Resume: a second handle continues the study with its configuration and numbering.

use super::*;

// ------------------------------------------------------------------- resume

/// A study written by one handle is picked up by a second one against the same
/// storage, with the same configuration and contiguous numbering.
#[test]
fn a_second_handle_resumes_the_study() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let space = one_param_space();

    let first = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(3))
        .worker(WorkerId::new(1))
        .create(
            StudyConfig::new("resumable")
                .with_seed(71)
                .with_space(space),
        )
        .unwrap();
    first
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .unwrap();
    let before = assignments(&first);
    let id = first.id();
    drop(first);

    let second = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(5))
        .worker(WorkerId::new(2))
        .load(id)
        .unwrap();
    assert_eq!(second.config().seed(), 71, "the seed comes from storage");
    assert_eq!(second.worker(), WorkerId::new(2));

    second
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .unwrap();

    let after = assignments(&second);
    assert_eq!(
        after.keys().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4],
        "numbering continues, contiguous, from where storage left it"
    );
    for (number, params) in &before {
        assert_eq!(after.get(number), Some(params), "history is not rewritten");
    }
    assert_eq!(
        second.trial_count().unwrap(),
        5,
        "the trial budget counts the trials already in the study"
    );
}

/// Two handles against one storage interleave without colliding — the
/// multi-worker case in miniature.
#[test]
fn two_handles_share_one_study_without_colliding() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let cfg = StudyConfig::new("shared").with_seed(73);
    let a = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .worker(WorkerId::new(1))
        .create(cfg)
        .unwrap();
    let b = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .worker(WorkerId::new(2))
        .load(a.id())
        .unwrap();

    let mut numbers = Vec::new();
    for _ in 0..3 {
        let ctx_a = a.ask().unwrap().unwrap();
        let ctx_b = b.ask().unwrap().unwrap();
        numbers.push(ctx_a.meta().number.get());
        numbers.push(ctx_b.meta().number.get());
        a.tell(ctx_a, 1.0.into()).unwrap();
        b.tell(ctx_b, 2.0.into()).unwrap();
    }
    numbers.sort_unstable();
    assert_eq!(numbers, vec![0, 1, 2, 3, 4, 5], "no gaps, no duplicates");
    assert_eq!(a.trial_count().unwrap(), 6);
}

/// `ask` reports a spent budget as `Ok(None)` — a normal stop, not an error.
#[test]
fn ask_reports_a_spent_budget_as_none() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("spent").with_seed(79))
        .unwrap();

    let ctx = study.ask().unwrap().expect("the first slot is free");
    study.tell(ctx, 1.0.into()).unwrap();
    assert!(study.ask().unwrap().is_none());
}
