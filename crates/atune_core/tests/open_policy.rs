#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "an integration test may panic and compare exact values"
)]
//! The open-space declaration surface, end to end: the per-parameter policy
//! slots, the write-once rule across surfaces, the closed-suggest refusal,
//! and the settled-replay exemption.
//!
//! Most studies here are too short for growth to fire, so their suggestions
//! still draw from the seed range — what is under test is the *declaration*
//! machinery the active half reads. The growth tests at the end of the file
//! drive the active half itself.

#[cfg(feature = "system")]
use std::path::PathBuf;
use std::sync::Arc;

use atune_core::error::Error;
use atune_core::id::StudyId;
use atune_core::objective::TrialCtx;
use atune_core::space::{Distribution, Open, ParamSpec, SpacePolicy, SpaceSchema};
#[cfg(feature = "system")]
use atune_core::storage::{JournalStorage, OutboxPhase};
use atune_core::storage::{MemStorage, Storage};
use atune_core::study::{Budget, Study, StudyConfig};

fn lr_policy() -> Open {
    Open::log(1e-5..=1e-2).up()
}

/// The crate's own self-cleaning temp-dir idiom (`journal_recovery.rs`) —
/// `atune_core` deliberately has no dev-dependency on `tempfile`.
#[cfg(feature = "system")]
struct TempDir {
    path: PathBuf,
}

#[cfg(feature = "system")]
impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "atune-open-policy-{tag}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

#[cfg(feature = "system")]
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// A declared-space study whose `lr` is open: the builder writes the slot at
/// create, `suggest_declared` resolves the parameter (the sanctioned
/// schema-walking spelling), and a closed caller-owned suggest is refused
/// with an `Incompatible` error.
#[test]
fn builder_policy_persists_and_the_closed_suggest_is_refused() {
    let schema =
        SpaceSchema::new([
            ParamSpec::new("lr", Distribution::float_log(1e-5, 1e-2).unwrap()).unwrap(),
        ])
        .unwrap();
    let study = Study::builder()
        .policy(SpacePolicy::new().insert("lr", lr_policy()).unwrap())
        .create(StudyConfig::new("declared-open").with_space(schema))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    // The sanctioned spelling for a declared space resolves normally.
    let value = ctx.suggest_declared("lr").unwrap();
    assert!(value.as_f64().is_some());
    study.tell(ctx, 0.5.into()).unwrap();

    // A caller-owned range on the open parameter is a contradiction the
    // closed suggest refuses, and the message names the fix.
    let mut ctx = study.ask().unwrap().unwrap();
    let refused = ctx.suggest_f64("lr", 1e-5..=1e-2, atune_core::space::Scale::Log);
    match refused {
        Err(Error::Incompatible { param, reason }) => {
            assert_eq!(param, "lr");
            assert!(
                reason.contains("declared open") && reason.contains("suggest_open"),
                "the refusal must name the fix: {reason}"
            );
        }
        other => panic!("a closed suggest on an open parameter must be refused, got {other:?}"),
    }
}

/// The builder refuses a policy whose seed contradicts the declared range —
/// one range, one home.
#[test]
fn builder_refuses_a_policy_disagreeing_with_the_declared_space() {
    let schema =
        SpaceSchema::new([
            ParamSpec::new("lr", Distribution::float_log(1e-5, 1e-1).unwrap()).unwrap(),
        ])
        .unwrap();
    let refused = Study::builder()
        .policy(SpacePolicy::new().insert("lr", lr_policy()).unwrap())
        .create(StudyConfig::new("disagreeing").with_space(schema));
    assert!(
        matches!(refused, Err(Error::InvalidSpace(_))),
        "a policy seeding a different range than the declared space must be refused"
    );
}

/// Define-by-run: the first `suggest_open_f64` IS the declaration — it
/// registers the slot — and a later trial passing a *different* policy is
/// the write-once refusal, while an equal one resolves.
#[test]
fn first_suggest_open_registers_and_a_disagreeing_later_one_is_refused() {
    let study = Study::builder()
        .create(StudyConfig::new("define-by-run-open"))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let first = ctx.suggest_open_f64("lr", lr_policy()).unwrap();
    assert!(
        (1e-5..=1e-2).contains(&first),
        "drawn from the seed: {first}"
    );
    study.tell(ctx, 0.1.into()).unwrap();

    // Equal policy: fine, and the value re-draws from the same seed.
    let mut ctx = study.ask().unwrap().unwrap();
    ctx.suggest_open_f64("lr", lr_policy()).unwrap();
    study.tell(ctx, 0.2.into()).unwrap();

    // Disagreeing seed: refused, naming both.
    let mut ctx = study.ask().unwrap().unwrap();
    let refused = ctx.suggest_open_f64("lr", Open::log(1e-5..=1e-1).up());
    assert!(
        matches!(refused, Err(Error::Incompatible { .. })),
        "a policy is fixed when first declared, got {refused:?}"
    );
    // ... and so is a policy differing only in its knobs, not its seed.
    let refused = ctx.suggest_open_f64("lr", lr_policy().max_expansions(4));
    assert!(
        matches!(refused, Err(Error::Incompatible { .. })),
        "the whole policy is write-once, not only the seed, got {refused:?}"
    );
    study.tell_failed(ctx, "declaration disagreed").unwrap();
}

/// The typed spellings police their own seed kind.
#[test]
fn suggest_open_kinds_must_match_their_seed() {
    let study = Study::builder()
        .create(StudyConfig::new("kind-mismatch"))
        .unwrap();
    let mut ctx = study.ask().unwrap().unwrap();
    assert!(matches!(
        ctx.suggest_open_f64("width", Open::new(Distribution::int(64, 512).unwrap())),
        Err(Error::InvalidSpace(_))
    ));
    assert!(matches!(
        ctx.suggest_open_int("lr", lr_policy()),
        Err(Error::InvalidSpace(_))
    ));
    // An unordered seed is refused by `Open::validate` itself.
    assert!(matches!(
        ctx.suggest_open_f64("flag", Open::new(Distribution::boolean())),
        Err(Error::Unsupported(_))
    ));
    study.tell_failed(ctx, "kind mismatches").unwrap();
}

/// Structural race removal, exercised for real: two workers register
/// *different* parameters concurrently on one journal-backed study, and
/// neither write is lost — `Scope`s are independent keys.
#[cfg(feature = "system")]
#[test]
fn two_workers_registering_different_parameters_lose_neither() {
    let dir = TempDir::new("racing");
    let path = dir.join("racing.atj");
    let storage: Arc<dyn Storage> = Arc::new(JournalStorage::open(&path).unwrap());
    let study = Study::builder()
        .storage(Arc::clone(&storage))
        .create(StudyConfig::new("racing"))
        .unwrap();
    let id = study.id();

    std::thread::scope(|scope| {
        for name in ["lr", "width"] {
            let worker = Study::builder()
                .storage(Arc::clone(&storage))
                .load(id)
                .unwrap();
            scope.spawn(move || {
                let mut ctx = worker.ask().unwrap().unwrap();
                match name {
                    "lr" => {
                        ctx.suggest_open_f64("lr", lr_policy()).unwrap();
                    }
                    _ => {
                        ctx.suggest_open_int(
                            "width",
                            Open::new(Distribution::int(64, 512).unwrap()).up(),
                        )
                        .unwrap();
                    }
                }
                // The terminal transition is committed before a competing
                // handle's finalization claim can be recovered. That handle
                // may therefore report typed backpressure even though this
                // worker's terminal result is durable; never retry the
                // terminal call, and reject any other error.
                match worker.tell(ctx, 0.0.into()) {
                    Ok(()) | Err(Error::Backpressure(_)) => {}
                    Err(error) => panic!("unexpected terminal error: {error}"),
                }
            });
        }
    });

    // The two terminal records and any deferred outbox work are recoverable
    // after the contending workers have joined.
    let reader = Study::builder()
        .storage(Arc::clone(&storage))
        .load(id)
        .unwrap();
    reader.recover_finalizations().unwrap();
    let recovered = reader.view().unwrap();
    assert_eq!(recovered.completed().count(), 2);
    assert!(
        storage
            .trial_lifecycle()
            .unwrap()
            .list_outbox()
            .unwrap()
            .iter()
            .all(|record| record.phase == OutboxPhase::Done)
    );

    // Both slots survived: a third worker's suggests agree with both.
    let mut ctx = reader.ask().unwrap().unwrap();
    ctx.suggest_open_f64("lr", lr_policy()).unwrap();
    ctx.suggest_open_int("width", Open::new(Distribution::int(64, 512).unwrap()).up())
        .unwrap();
    reader.tell(ctx, 0.0.into()).unwrap();
}

/// A held-out replay answers `suggest_open_*` from the trial's own record
/// and registers nothing: an unknown name is `UnknownParam`, not a
/// policy write against an immutable trial.
#[test]
fn a_held_out_replay_answers_from_the_record_and_registers_nothing() {
    use atune_core::seed_protocol::SeedProtocol;

    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::clone(&storage))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(1).with_test_seeds(1))
        .create(StudyConfig::new("replay-open"))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let tuned = ctx.suggest_open_f64("lr", lr_policy()).unwrap();
    study.tell(ctx, 0.3.into()).unwrap();

    let report = study
        .reevaluate(
            move |ctx: &mut TrialCtx<'_>| -> atune_core::error::Result<
                atune_core::objective::Outcome,
            > {
                let replayed = ctx.suggest_open_f64("lr", lr_policy())?;
                assert_eq!(replayed, tuned, "the replay answers by value");
                // A name the record never drew is a typed refusal, not a
                // registration against the finished trial.
                let unknown = ctx.suggest_open_f64("never_drawn", lr_policy());
                assert!(matches!(unknown, Err(Error::UnknownParam(_))));
                Ok(1.0.into())
            },
            1,
        )
        .unwrap();
    assert_eq!(
        report.entries.first().map(|entry| entry.test_value),
        Some(1.0)
    );
    // ... and the never-drawn name registered no slot: a fresh live trial's
    // first `suggest_open_*` for it succeeds as a *first* declaration with a
    // different seed, which the write-once rule would refuse had the replay
    // leaked one.
    let mut ctx = study.ask().unwrap().unwrap();
    ctx.suggest_open_f64("never_drawn", Open::log(1e-4..=1e-1).up())
        .unwrap();
    study.tell(ctx, 0.0.into()).unwrap();
}

/// Growth, end to end through the real loop: a pressed open bound **grows
/// mid-study** — later trials draw and record ranges wider than the seed —
/// the growth decision is emitted as a [`StudyEvent`], and a study whose
/// optimum is interior never moves at all.
#[test]
fn an_open_bound_grows_through_the_real_study_loop() {
    use std::sync::Mutex;

    use atune_core::space::{Assignment, ParamSpec, ParamValue, Scale, SpaceSchema};
    use atune_core::study::StudyEvent;

    let schema =
        SpaceSchema::new([ParamSpec::new("x", Distribution::float(0.0, 100.0).unwrap()).unwrap()])
            .unwrap();
    let events: Arc<Mutex<Vec<StudyEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    let study = Study::builder()
        .policy(
            SpacePolicy::new()
                .insert("x", Open::linear(0.0..=100.0).up())
                .unwrap(),
        )
        .observer(Arc::new(move |event: &StudyEvent| {
            sink.lock().unwrap().push(*event);
        }))
        .create(
            StudyConfig::new("grows-live")
                .with_seed(11)
                .with_space(schema),
        )
        .unwrap();

    // Sixteen enqueued configurations press the upper band (uniform draws
    // alone cannot reach 50% pressure), and the objective ranks the pressed
    // ones best.
    for i in 0..24_i32 {
        let x = if i < 12 {
            99.0 + f64::from(i) * 0.05
        } else {
            f64::from(i)
        };
        let mut fixed = Assignment::new();
        fixed.insert("x", ParamValue::F64(x));
        study
            .enqueue(atune_core::trial::TrialTemplate::fixed(fixed))
            .unwrap();
    }
    for _ in 0..80 {
        let mut ctx = study.ask().unwrap().unwrap();
        let x = ctx.suggest_declared("x").unwrap().as_f64().unwrap();
        study.tell(ctx, (-x).into()).unwrap();
    }

    let view = study.view().unwrap();
    let widest = view
        .completed()
        .filter_map(|trial| match trial.distributions.get("x") {
            Some(Distribution::Float { high, .. }) => Some(*high),
            _ => None,
        })
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        widest > 100.0,
        "the recorded per-trial audit trail must show a grown range, got {widest}"
    );
    let grew = events
        .lock()
        .unwrap()
        .iter()
        .any(|event| matches!(event, StudyEvent::SpaceGrowthDecided { .. }));
    assert!(grew, "the growth decision must be emitted as an event");

    // Control: an interior optimum never grows.
    let schema =
        SpaceSchema::new([ParamSpec::new("x", Distribution::float(0.0, 100.0).unwrap()).unwrap()])
            .unwrap();
    let control = Study::builder()
        .policy(
            SpacePolicy::new()
                .insert("x", Open::linear(0.0..=100.0).up())
                .unwrap(),
        )
        .create(
            StudyConfig::new("stays-put")
                .with_seed(11)
                .with_space(schema),
        )
        .unwrap();
    for _ in 0..80 {
        let mut ctx = control.ask().unwrap().unwrap();
        let x = ctx
            .suggest_f64("y_closed", 0.0..=1.0, Scale::Linear)
            .unwrap();
        let center = ctx.suggest_declared("x").unwrap().as_f64().unwrap();
        control
            .tell(ctx, ((center - 50.0).powi(2) + x).into())
            .unwrap();
    }
    let view = control.view().unwrap();
    for trial in view.completed() {
        if let Some(Distribution::Float { high, .. }) = trial.distributions.get("x") {
            assert!(
                (*high - 100.0).abs() < f64::EPSILON,
                "an interior optimum must never move the bound, got {high}"
            );
        }
    }
}

fn create_pressed_constrained_study(storage: &Arc<dyn Storage>) -> StudyId {
    use atune_core::space::{Assignment, ParamValue};

    let schema =
        SpaceSchema::new([ParamSpec::new("x", Distribution::float(0.0, 100.0).unwrap()).unwrap()])
            .unwrap();
    let study = Study::builder()
        .storage(Arc::clone(storage))
        .policy(
            SpacePolicy::new()
                .insert("x", Open::linear(0.0..=100.0).up())
                .unwrap(),
        )
        .budget(Budget::trials(16))
        .create(StudyConfig::new("reopen-hydrated-growth").with_space(schema))
        .unwrap();

    // The objective makes the infeasible upper-bound points attractive. The
    // feasible points are deliberately interior, so only an objective-first
    // growth replay can justify pressing the open upper side.
    for number in 0..16_u64 {
        let offset = f64::from(u32::try_from(number).unwrap());
        let value = if number < 4 {
            99.0 + offset * 0.1
        } else {
            f64::from(u32::try_from(number - 4).unwrap())
        };
        let mut fixed = Assignment::new();
        fixed.insert("x", ParamValue::F64(value));
        study
            .enqueue(atune_core::trial::TrialTemplate::fixed(fixed))
            .unwrap();
    }
    for _ in 0..16 {
        let mut ctx = study.ask().unwrap().unwrap();
        let x = ctx.suggest_declared("x").unwrap().as_f64().unwrap();
        ctx.record_constraints(&[if x > 90.0 { 1.0 } else { -1.0 }])
            .unwrap();
        study.tell(ctx, (-x).into()).unwrap();
    }
    study.id()
}

fn assert_reopened_growth_uses_hydrated_constraints(storage: Arc<dyn Storage>, study_id: StudyId) {
    let study = Study::builder()
        .storage(storage)
        .budget(Budget::trials(17))
        .load(study_id)
        .unwrap();
    let mut ctx = study.ask().unwrap().unwrap();
    let x = ctx.suggest_declared("x").unwrap().as_f64().unwrap();
    study.tell(ctx, (-x).into()).unwrap();

    let view = study.view().unwrap();
    let trial = view.all().find(|trial| trial.number.get() == 16).unwrap();
    let high = match trial.distributions.get("x") {
        Some(Distribution::Float { high, .. }) => *high,
        other => panic!("reopened trial has no float audit distribution: {other:?}"),
    };
    assert!(
        high <= 100.0,
        "growth must rank hydrated feasible points over attractive infeasible points, got high={high}"
    );
}

#[test]
fn reopened_memory_open_policy_growth_uses_hydrated_constraints() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = create_pressed_constrained_study(&storage);
    assert_reopened_growth_uses_hydrated_constraints(storage, study);
}

#[cfg(feature = "system")]
#[test]
fn reopened_journal_open_policy_growth_uses_hydrated_constraints() {
    let dir = TempDir::new("reopen-hydrated");
    let path = dir.join("study.atj");
    let study;
    {
        let storage: Arc<dyn Storage> = Arc::new(JournalStorage::open(&path).unwrap());
        study = create_pressed_constrained_study(&storage);
    }
    let storage: Arc<dyn Storage> = Arc::new(JournalStorage::open(&path).unwrap());
    assert_reopened_growth_uses_hydrated_constraints(storage, study);
}
