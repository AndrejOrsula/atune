//! End-to-end proofs for the public `atune` facade.
//!
//! These tests exercise the study surface a downstream application can build
//! on: samplers, schedulers, multi-seed evaluation, checkpoint lineage, the
//! durable journal and `SQLite` backends, and the subprocess executor. They use
//! deterministic objectives and only facade paths, as a dependent crate would.
//! The subprocess case runs a `/bin/sh` script on Unix; nothing else needs an
//! external executable.
//!
//! The file also pins the Oniro facade contract, the subset Oniro builds on: the
//! `oniro_facade` module names every pinned item once, the compiler resolves each one,
//! and the rendered list must equal `tests/fixtures/oniro-facade-v1.txt` byte
//! for byte. Regenerate the fixture after a deliberate, additive change with
//! `ATUNE_BLESS_FACADE_CONTRACT=1 cargo test -p atune --test facade_contract`.

#![allow(missing_docs)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "a contract test may unwrap, panic, and compare exact values"
)]
#![allow(
    clippy::doc_markdown,
    reason = "test-only prose names facade types plainly"
)]
#![allow(
    clippy::cast_precision_loss,
    reason = "the mock objective casts tiny counters (seed % 11, a step budget) to f64; the values are far below f64's 2^52 exact-integer range, so no precision is lost"
)]

use atune::objective::{Outcome, TrialCtx};
use atune::sampler::{Dehb, Tpe};
use atune::scheduler::{AshaPruner, Pbt};
use atune::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune::space::{Distribution, SpaceSchema, dsl};
use atune::storage::{MemStorage, Storage};
use atune::study::{Budget, Direction, Study, StudyConfig};
use atune::trial::TrialState;
use atune::{Random, Sampler, Scheduler};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// Deterministic in-memory objective used by the facade contract cases.
// ---------------------------------------------------------------------------

/// The bowl objective at learning rate `lr` (peak 500 at `lr = 1e-3`).
fn bowl(lr: f64) -> f64 {
    let x = lr.log10();
    500.0 - 400.0 * (x + 3.0) * (x + 3.0)
}

/// A small, deterministic per-seed jitter, so common-random-numbers pairing is
/// observable (equal seeds ⇒ equal jitter) without swamping the bowl.
fn jitter(seed: u64) -> f64 {
    ((seed % 11) as f64 - 5.0) * 0.02
}

/// The objective after `progress` accumulated env-steps, saturating at
/// `horizon`.
fn curve(lr: f64, seed: u64, progress: u64, horizon: u64) -> f64 {
    let learn = (progress as f64 / horizon as f64).min(1.0);
    bowl(lr) * learn + jitter(seed)
}

/// A space of one log-scaled learning rate, lowered through the facade DSL.
fn lr_schema(spec: &str) -> SpaceSchema {
    dsl::parse_schema([("train.learning_rate", spec)]).unwrap()
}

/// The distribution the space above declares — the exact one the objective must
/// `suggest` under so the study loop replays the ask-time joint draw.
fn lr_dist(spec: &str) -> Distribution {
    dsl::parse(spec).unwrap()
}

/// Every trial of a finished study, in trial-number order.
fn trials_of(study: &Study) -> Vec<atune::trial::FrozenTrial> {
    let mut trials: Vec<_> = study.view().unwrap().all().cloned().collect();
    trials.sort_by_key(|t| t.number.get());
    trials
}

// ---------------------------------------------------------------------------
// 1. In-process pruning loop: build a study with memory storage, the in-house
// Tpe sampler, and an ASHA pruner, then report a curve and checkpoints.
// ---------------------------------------------------------------------------

#[test]
fn the_in_process_asha_loop_reports_a_curve_records_checkpoints_and_prunes() {
    const RUNGS: [u64; 3] = [4, 8, 12];
    const HORIZON: u64 = 12;
    let spec = "loguniform(3e-4, 3e-3)"; // the bowl stays > 390 over this range
    let dist = lr_dist(spec);

    let cfg = StudyConfig::new("oniro-tune-asha")
        .with_seed(21)
        .with_directions([Direction::Maximize])
        .unwrap()
        .with_space(lr_schema(spec));

    let storage: Arc<dyn Storage> = atune::open_storage(":memory:").unwrap();
    let sampler: Arc<dyn Sampler> = Arc::new(Tpe::new());
    let scheduler: Arc<dyn Scheduler> = Arc::new(AshaPruner::new(4, 8, 2).unwrap());

    let study = Study::builder()
        .parallelism(1)
        .budget(Budget::trials(8))
        .storage(storage)
        .sampler(sampler)
        .scheduler(scheduler)
        .create(cfg)
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> atune::Result<Outcome> {
            // An ordinary (unforked) trial starts fresh; a forked/resumed one
            // would read a reference here. Pinned so the surface is exercised.
            let started_from = ctx.parent_checkpoint().map(str::to_owned);
            assert!(started_from.is_none(), "no fork under a pure pruner");

            let lr = ctx
                .suggest("train.learning_rate", &dist)?
                .as_f64()
                .expect("a float distribution suggests a float");
            let number = ctx.meta().number.get();
            let mut last = f64::NEG_INFINITY;
            for &rung in &RUNGS {
                let value = curve(lr, ctx.replicate_seed(), rung, HORIZON);
                // atune moves references, never bytes: this is a run-dir path an
                // objective (or the subprocess it launches) would restore from.
                ctx.record_checkpoint(rung, format!("runs/t{number}-r{rung}"))?;
                // The scheduler is consulted here; `?` turns a prune into an
                // early, recorded stop.
                ctx.report(rung, &[value])?;
                last = value;
            }
            Ok(last.into())
        })
        .unwrap();

    let trials = trials_of(&study);
    assert_eq!(trials.len(), 8);

    // ASHA pruned at least one trial, and every prune landed on a rung boundary
    // (never mid-segment) — the observable consequence of live rung pruning.
    let pruned: Vec<_> = trials
        .iter()
        .filter(|t| t.state == TrialState::Pruned)
        .collect();
    assert!(
        !pruned.is_empty(),
        "ASHA (min=4,max=8,eta=2) must prune at least one of eight trials; states: {:?}",
        trials
            .iter()
            .map(|t| (t.number.get(), t.state))
            .collect::<Vec<_>>()
    );
    for trial in &pruned {
        let last_step = trial
            .intermediates
            .last()
            .expect("a pruned trial reported")
            .0;
        assert!(
            last_step < 12,
            "a prune stops before the finish, got {last_step}"
        );
        assert!(
            [4, 8].contains(&last_step),
            "a prune lands on a rung, got {last_step}"
        );
        // A pruned trial's objective value is its last intermediate report.
        assert_eq!(
            trial.single_objective_value().unwrap(),
            trial.intermediates.last().unwrap().1[0]
        );
    }

    // The checkpoint references round-trip out of storage: a completed trial
    // recorded one per rung it ran, and `latest_checkpoint` returns the most
    // advanced — the reference a fork/resume would start from.
    let completed = trials
        .iter()
        .find(|t| t.state == TrialState::Complete)
        .expect("at least one trial survives every rung");
    let checkpoints = study
        .trial_checkpoints(completed.id)
        .unwrap()
        .expect("a checkpoint-recording trial stores its references");
    assert_eq!(checkpoints.refs.keys().copied().collect::<Vec<_>>(), RUNGS);
    let number = completed.number.get();
    assert_eq!(checkpoints.refs[&12], format!("runs/t{number}-r12"));
    assert_eq!(
        study.latest_checkpoint(completed.id).unwrap().as_deref(),
        Some(format!("runs/t{number}-r12").as_str())
    );
    // A pruned trial recorded checkpoints only for the rungs it actually ran.
    let pruned0 = pruned[0];
    let ran = study.trial_checkpoints(pruned0.id).unwrap().unwrap();
    assert_eq!(ran.refs.len(), pruned0.intermediates.len());
}

// ---------------------------------------------------------------------------
// 2. Multi-seed protocol: a k=3 paired-CRN / IQM tune fan and the held-out
// test-seed `reevaluate` stage.
// ---------------------------------------------------------------------------

#[test]
fn the_multi_seed_protocol_fans_the_objective_and_reevaluates_on_test_seeds() {
    let spec = "loguniform(1e-5, 1e-2)";
    let dist = lr_dist(spec);

    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_test_seeds(5)
        .with_pairing(Pairing::Paired)
        .with_aggregate(Aggregate::Iqm);

    let cfg = StudyConfig::new("oniro-tune-multiseed")
        .with_seed(11)
        .with_directions([Direction::Maximize])
        .unwrap()
        .with_space(lr_schema(spec))
        .with_seed_protocol(protocol);

    let study = Study::builder()
        .parallelism(1)
        .budget(Budget::trials(4))
        .storage(atune::open_storage(":memory:").unwrap())
        .sampler(Arc::new(Tpe::new()))
        .create(cfg)
        .unwrap();

    // Count objective evaluations, to prove the fan really runs it k times.
    let calls = Arc::new(AtomicUsize::new(0));
    let objective = {
        let calls = Arc::clone(&calls);
        let dist = dist.clone();
        move |ctx: &mut TrialCtx<'_>| -> atune::Result<Outcome> {
            calls.fetch_add(1, Ordering::SeqCst);
            let lr = ctx
                .suggest("train.learning_rate", &dist)?
                .as_f64()
                .expect("float");
            // The replicate seed is the CRN seed; reading it is what makes each
            // replicate a distinct evaluation of the same configuration.
            Ok((bowl(lr) + jitter(ctx.replicate_seed())).into())
        }
    };

    study.optimize(&objective).unwrap();

    // 4 trials × a k=3 fan = 12 evaluations.
    assert_eq!(study.trial_count().unwrap(), 4);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        12,
        "a k=3 fan runs the objective 3× per trial"
    );

    // Each trial stored its per-seed fan; the three replicates carry distinct
    // seeds and (because the seed reaches the objective) distinct values.
    for trial in trials_of(&study) {
        let fan = study
            .trial_fan(trial.id)
            .unwrap()
            .expect("a fanned trial stores its replicate fan");
        assert_eq!(fan.tune.len(), 3, "k=3 tune replicates");
        assert_ne!(
            fan.tune[0].values[0], fan.tune[1].values[0],
            "the per-replicate CRN seed must reach the objective"
        );
    }

    // The held-out re-evaluation stage: the top-2 tune configs are re-ranked on
    // the disjoint 5-seed test split. That is 2 configs × 5 test seeds = 10 more
    // evaluations, and the report carries the test-seed-ranked best.
    // Re-ranking on these seeds checks selection, not an unbiased final estimate.
    let before = calls.load(Ordering::SeqCst);
    let report = study.reevaluate(&objective, 2).unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst) - before,
        10,
        "reevaluate runs top_k=2 configs on 5 test seeds each"
    );
    assert_eq!(report.entries.len(), 2);
    assert!(
        report.best.is_some(),
        "the study's honest answer is test-seed-ranked"
    );
    assert!(report.best_entry().is_some());
    // Each re-evaluated trial now also carries its 5 test replicates.
    let best_number = report.best.unwrap();
    let best = trials_of(&study)
        .into_iter()
        .find(|t| t.number == best_number)
        .unwrap();
    assert_eq!(study.trial_fan(best.id).unwrap().unwrap().test.len(), 5);
}

// ---------------------------------------------------------------------------
// 3. PBT fork: a child reads its parent's checkpoint and continues the resource
// axis.
// ---------------------------------------------------------------------------

#[test]
fn pbt_forks_a_trial_and_the_child_reads_its_parent_checkpoint() {
    const RUNGS: [u64; 3] = [4, 8, 12];
    const HORIZON: u64 = 12;
    let spec = "loguniform(3e-4, 3e-3)";
    let dist = lr_dist(spec);

    let cfg = StudyConfig::new("oniro-tune-pbt")
        .with_seed(21)
        .with_directions([Direction::Maximize])
        .unwrap()
        .with_space(lr_schema(spec));

    // Pbt decides every 4 steps, exploiting the bottom half from the top half.
    // Random sampler so the population spreads.
    let pbt = Pbt::new(4)
        .unwrap()
        .with_bottom_fraction(0.5)
        .with_top_fraction(0.5);

    let study = Study::builder()
        .parallelism(1)
        .budget(Budget::trials(10))
        .storage(atune::open_storage(":memory:").unwrap())
        .sampler(Arc::new(Random::new()))
        .scheduler(Arc::new(pbt))
        .create(cfg)
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> atune::Result<Outcome> {
            // The fork/resume seam: a child continues its parent's resource axis
            // from the checkpoint it inherited, rather than restarting at zero.
            let inherited = ctx.parent_checkpoint().map(str::to_owned);
            let base = ctx.parent_step().unwrap_or(0);
            let lr = ctx
                .suggest("train.learning_rate", &dist)?
                .as_f64()
                .expect("float");
            let number = ctx.meta().number.get();
            let mut last = f64::NEG_INFINITY;
            for &rung in &RUNGS {
                let step = base + rung;
                // Encode the provenance into the reference, so the assertion can
                // prove the child actually consumed `parent_checkpoint`.
                let reference = match &inherited {
                    Some(parent) => format!("fork-of[{parent}]@{step}"),
                    None => format!("root/t{number}@{step}"),
                };
                ctx.record_checkpoint(step, reference)?;
                let value = curve(lr, ctx.replicate_seed(), step, HORIZON);
                ctx.report(step, &[value])?;
                last = value;
            }
            Ok(last.into())
        })
        .unwrap();

    let trials = trials_of(&study);
    let forked: Vec<_> = trials.iter().filter(|t| t.parent.is_some()).collect();
    assert!(
        !forked.is_empty(),
        "Pbt must fork at least one underperformer over ten trials"
    );

    for child in &forked {
        // The child's first recorded checkpoint proves it read a non-None
        // `parent_checkpoint` (only a fork child records a `fork-of[..]` ref).
        let refs = study.trial_checkpoints(child.id).unwrap().unwrap();
        let first = refs.refs.values().next().expect("a first segment");
        assert!(
            first.starts_with("fork-of["),
            "a fork child's first checkpoint must carry its parent's reference, got {first}"
        );
        // And its first report landed past step 0 — it continued the parent's
        // resource axis via `parent_step`, not restarted it.
        let first_step = child.intermediates.first().unwrap().0;
        assert!(
            first_step > 0,
            "a fork continues the parent's axis, got {first_step}"
        );
    }

    // The genealogy is reconstructable from storage alone.
    let lineage = study.lineage().unwrap();
    assert!(
        lineage.iter().any(|e| e.parent.is_some()),
        "a fork lineage survives to storage"
    );
}

// ---------------------------------------------------------------------------
// 4. Sampler selection: Tpe, Dehb, and Random each drive a real facade study.
// ---------------------------------------------------------------------------

#[test]
fn tpe_dehb_and_random_each_drive_a_study_through_the_facade() {
    let spec = "loguniform(1e-5, 1e-2)";

    let run = |sampler: Arc<dyn Sampler>, name: &str| -> f64 {
        let cfg = StudyConfig::new(name)
            .with_seed(7)
            .with_directions([Direction::Maximize])
            .unwrap()
            .with_space(lr_schema(spec));
        let study = Study::builder()
            .parallelism(1)
            .budget(Budget::trials(20))
            .storage(Arc::new(MemStorage::new()))
            .sampler(sampler)
            .create(cfg)
            .unwrap();
        let dist = lr_dist(spec);
        study
            .optimize(move |ctx: &mut TrialCtx<'_>| -> atune::Result<Outcome> {
                let lr = ctx
                    .suggest("train.learning_rate", &dist)?
                    .as_f64()
                    .expect("float");
                Ok(bowl(lr).into())
            })
            .unwrap();
        assert_eq!(study.trial_count().unwrap(), 20);
        study
            .best_trial()
            .unwrap()
            .unwrap()
            .single_objective_value()
            .unwrap()
    };

    // Each facade sampler is a working `Arc<dyn Sampler>` and drives the same
    // study builder. Tpe concentrates near the bowl peak (500 at lr=1e-3).
    let tpe = run(Arc::new(Tpe::new()), "sampler-tpe");
    let random = run(Arc::new(Random::new()), "sampler-random");
    let dehb = run(Arc::new(Dehb::new(1, 27).unwrap()), "sampler-dehb");

    assert!(tpe > 499.0, "Tpe should approach the bowl peak, got {tpe}");
    assert!(
        random > 0.0,
        "Random should still find a decent config, got {random}"
    );
    // Dehb is a valid sampler through the facade and produces a real best value
    // (its multi-fidelity edge is a budget property).
    assert!(
        dehb.is_finite(),
        "Dehb drives the study to a finite best, got {dehb}"
    );
}

// ---------------------------------------------------------------------------
// 5–6. Durable backends: a study on the journal and on SQLite survives its
// process, and a fresh handle opened by spec string resumes it.
// ---------------------------------------------------------------------------

/// A self-cleaning temporary directory (the facade takes no `tempfile`
/// dev-dependency).
#[cfg(feature = "system")]
struct TempDir {
    path: std::path::PathBuf,
}

#[cfg(feature = "system")]
impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "atune-facade-contract-{tag}-{}-{serial}",
            std::process::id()
        ));
        std::fs::create_dir(&path).expect("create a facade contract temp dir");
        Self { path }
    }
}

#[cfg(feature = "system")]
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Runs four trials of a rung-reporting, checkpoint-recording objective on the
/// backend `open` creates at `file`, drops every handle, reopens the same file
/// through [`atune::open_storage`], and resumes the study to eight trials.
#[cfg(feature = "system")]
fn a_durable_study_resumes_from_a_reopened_backend(
    file: &str,
    open: impl FnOnce(&std::path::Path) -> Arc<dyn Storage>,
) {
    const RUNGS: [u64; 3] = [4, 8, 12];
    let spec = "loguniform(3e-4, 3e-3)";
    let temp = TempDir::new(file);
    let path = temp.path.join(file);

    let objective = {
        let dist = lr_dist(spec);
        move |ctx: &mut TrialCtx<'_>| -> atune::Result<Outcome> {
            let lr = ctx
                .suggest("train.learning_rate", &dist)?
                .as_f64()
                .expect("float");
            let number = ctx.meta().number.get();
            let mut last = f64::NEG_INFINITY;
            for &rung in &RUNGS {
                let value = curve(lr, ctx.replicate_seed(), rung, 12);
                ctx.record_checkpoint(rung, format!("runs/t{number}-r{rung}"))?;
                ctx.report(rung, &[value])?;
                last = value;
            }
            Ok(last.into())
        }
    };
    let scheduler = || -> Arc<dyn Scheduler> { Arc::new(AshaPruner::new(4, 8, 2).unwrap()) };

    let (id, first_session) = {
        let study = Study::builder()
            .parallelism(1)
            .budget(Budget::trials(4))
            .storage(open(&path))
            .sampler(Arc::new(Tpe::new()))
            .scheduler(scheduler())
            .create(
                StudyConfig::new(format!("oniro-tune-{file}"))
                    .with_seed(5)
                    .with_directions([Direction::Maximize])
                    .unwrap()
                    .with_space(lr_schema(spec)),
            )
            .unwrap();
        study.optimize(&objective).unwrap();
        (study.id(), trials_of(&study))
    };
    assert_eq!(first_session.len(), 4);

    // A new handle, opened by the spec string a CLI or config file would carry.
    let reopened = atune::open_storage(path.to_str().expect("a UTF-8 temp path")).unwrap();
    let study = Study::builder()
        .parallelism(1)
        .budget(Budget::trials(8))
        .storage(reopened)
        .sampler(Arc::new(Tpe::new()))
        .scheduler(scheduler())
        .load(id)
        .unwrap();

    // The first session's trials, reports and checkpoint references came back
    // from the file unchanged.
    let restored = trials_of(&study);
    assert_eq!(restored.len(), 4);
    for (before, after) in first_session.iter().zip(&restored) {
        assert_eq!(before.number, after.number);
        assert_eq!(before.state, after.state);
        assert_eq!(before.params, after.params);
        assert_eq!(before.intermediates, after.intermediates);
        let refs = study.trial_checkpoints(after.id).unwrap().unwrap();
        assert_eq!(refs.refs.len(), after.intermediates.len());
    }

    // The budget counts durable trial records, so the resume adds four more.
    study.optimize(&objective).unwrap();
    let all = trials_of(&study);
    assert_eq!(study.trial_count().unwrap(), 8);
    assert_eq!(
        all.iter().map(|t| t.number.get()).collect::<Vec<_>>(),
        (0..8).collect::<Vec<u64>>()
    );
    assert!(study.best_trial().unwrap().is_some());
}

#[cfg(feature = "system")]
#[test]
fn a_journal_study_resumes_through_the_facade() {
    use atune::storage::JournalStorage;
    a_durable_study_resumes_from_a_reopened_backend("study.atj", |path| {
        Arc::new(JournalStorage::open(path).unwrap())
    });
}

#[cfg(feature = "sqlite")]
#[test]
fn a_sqlite_study_resumes_through_the_facade() {
    use atune::storage::SqliteStorage;
    a_durable_study_resumes_from_a_reopened_backend("study.db", |path| {
        Arc::new(SqliteStorage::open(path).unwrap())
    });
}

// ---------------------------------------------------------------------------
// 7. The subprocess executor: each trial is a child process that reads its
// parameters from argv and the environment and reports through stdout and its
// exit status.
// ---------------------------------------------------------------------------

#[cfg(all(feature = "system", unix))]
#[test]
fn a_subprocess_objective_runs_through_the_facade() {
    use atune::exec::{
        CommandTemplate, DEFAULT_PARAM_PREFIX, ENV_SEED, ENV_TRIAL_NUMBER, PRUNE_EXIT_CODE,
        Subprocess,
    };
    use atune::storage::JournalStorage;
    use std::time::Duration;

    // The script below spells these names; they are part of the wire contract.
    assert_eq!(DEFAULT_PARAM_PREFIX, "ATUNE_PARAM_");
    assert_eq!(ENV_TRIAL_NUMBER, "ATUNE_TRIAL_NUMBER");
    assert_eq!(ENV_SEED, "ATUNE_SEED");
    assert_eq!(PRUNE_EXIT_CODE, 42);

    let temp = TempDir::new("subprocess");
    let script = temp.path.join("trial.sh");
    std::fs::write(
        &script,
        r#"[ "$ATUNE_PARAM_x" = "$1" ] || exit 3
[ -n "$CHILD_DEADLINE_MS" ] || exit 4
printf done > "marker-$ATUNE_TRIAL_NUMBER"
printf '{"value": %s, "checkpoint": "%s/t%s-s%s", "step": 3}\n' \
  "$1" "$CHILD_RUN_ROOT" "$ATUNE_TRIAL_NUMBER" "$ATUNE_SEED"
"#,
    )
    .unwrap();
    let schema = dsl::parse_schema([("x", "uniform(0, 1)")]).unwrap();

    let template = CommandTemplate::new("/bin/sh", [script.to_str().unwrap(), "{x}"]).unwrap();
    let executor = Subprocess::new(schema.clone(), template)
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX)
        .env("CHILD_RUN_ROOT", "runs")
        .deadline_env("CHILD_DEADLINE_MS")
        .working_dir(&temp.path)
        .timeout(Duration::from_secs(60));

    let storage = JournalStorage::open(temp.path.join("subprocess.atj")).unwrap();
    let study = Study::builder()
        .parallelism(1)
        .budget(Budget::trials(3))
        .storage(Arc::new(storage))
        .sampler(Arc::new(Tpe::new()))
        .create(
            StudyConfig::new("oniro-tune-subprocess")
                .with_seed(3)
                .with_space(schema.clone()),
        )
        .unwrap();
    executor.run(&study).unwrap();

    let trials = trials_of(&study);
    assert_eq!(trials.len(), 3);
    for trial in &trials {
        assert_eq!(
            trial.state,
            TrialState::Complete,
            "the child failed its environment checks: {trial:?}"
        );
        // The objective is the child's argv value, so the float made the
        // render, argv, stdout and parse round trip exactly.
        let x = trial
            .params
            .get("x")
            .and_then(atune::space::ParamValue::as_f64)
            .unwrap();
        assert_eq!(trial.single_objective_value(), Some(x));
        let number = trial.number.get();
        assert!(temp.path.join(format!("marker-{number}")).exists());
        let reference = study.latest_checkpoint(trial.id).unwrap().unwrap();
        let seed = reference
            .strip_prefix(&format!("runs/t{number}-s"))
            .expect("the checkpoint reference the child printed");
        seed.parse::<u64>().expect("the child saw a numeric seed");
    }

    // A custom prune code is honored through `optimize_with`, which takes the
    // executor as an ordinary objective.
    let prune = Subprocess::new(
        schema.clone(),
        CommandTemplate::new("/bin/sh", ["-c", "exit 7"]).unwrap(),
    )
    .unwrap()
    .prune_exit_code(7);
    let study = Study::builder()
        .budget(Budget::trials(2))
        .create(StudyConfig::new("oniro-prune").with_space(schema))
        .unwrap();
    study.optimize_with(&prune).unwrap();
    assert!(
        trials_of(&study)
            .iter()
            .all(|t| t.state == TrialState::Pruned)
    );
}

// ---------------------------------------------------------------------------
// 8. The Oniro facade contract, version 1: the pinned facade item list and its fixture.
// ---------------------------------------------------------------------------

/// The Oniro facade contract version 1 pins, one per line, as
/// `<gate> <kind> <path>`.
///
/// `gate` is the feature an item needs (`base` for none); `kind` is `type`,
/// `trait`, `fn` (free function or method), `const` or `variant`. Each entry
/// expands to one compile-time check that resolves the path in its namespace
/// (`as <type>` names one concrete instantiation of a generic function), so
/// a renamed, moved or removed item fails to compile here, and the rendered
/// list is what the fixture records.
mod oniro_facade {
    macro_rules! pinned {
        (@gate base $($check:tt)*) => { pinned!(@kind $($check)*); };
        (@gate system $($check:tt)*) => {
            #[cfg(feature = "system")]
            { pinned!(@kind $($check)*); }
        };
        (@gate sqlite $($check:tt)*) => {
            #[cfg(feature = "sqlite")]
            { pinned!(@kind $($check)*); }
        };
        (@kind type [$($path:tt)+]) => { let _ = ::core::marker::PhantomData::<$($path)+>; };
        (@kind trait [$($path:tt)+]) => {
            let _: ::core::option::Option<&dyn $($path)+> = ::core::option::Option::None;
        };
        (@kind fn [$($path:tt)+] as $sig:ty) => { let _: $sig = $($path)+; };
        (@kind fn [$($path:tt)+]) => { let _ = $($path)+; };
        (@kind const [$($path:tt)+]) => { let _ = $($path)+; };
        (@kind variant [$($path:tt)+]) => { let _ = $($path)+; };
        ($($gate:ident $kind:ident $head:ident $(:: $tail:ident)* $(as $sig:ty)?;)*) => {
            /// The rendered `<gate> <kind> <path>` lines, in declaration order.
            pub(super) const ITEMS: &[&str] = &[$(concat!(
                stringify!($gate), " ", stringify!($kind), " ",
                stringify!($head) $(, "::", stringify!($tail))*
            )),*];

            /// Resolves every pinned item; it does nothing at run time.
            #[allow(
                elided_lifetimes_in_paths,
                reason = "a type check names `TrialCtx` without a lifetime, as a path does"
            )]
            pub(super) fn resolve() {
                $(pinned!(@gate $gate $kind [$head $(:: $tail)*] $(as $sig)?);)*
            }
        };
    }

    /// The closure shape `optimize` and `reevaluate` accept, as a nameable type.
    type ClosureObjective =
        fn(&mut atune::objective::TrialCtx<'_>) -> atune::Result<atune::objective::Outcome>;

    pinned! {
        // The study builder and the study handle.
        base type atune::study::Study;
        base fn atune::study::Study::builder;
        base fn atune::study::Study::id;
        base fn atune::study::Study::optimize as fn(
            &atune::study::Study,
            ClosureObjective,
        ) -> atune::Result<()>;
        base fn atune::study::Study::optimize_with;
        base fn atune::study::Study::reevaluate as fn(
            &atune::study::Study,
            ClosureObjective,
            usize,
        ) -> atune::Result<atune::study::FinalReport>;
        base fn atune::study::Study::reevaluate_with;
        base fn atune::study::Study::best_trial;
        base fn atune::study::Study::trial_count;
        base fn atune::study::Study::trial_fan;
        base fn atune::study::Study::trial_checkpoints;
        base fn atune::study::Study::latest_checkpoint;
        base type atune::study::StudyBuilder;
        base fn atune::study::StudyBuilder::parallelism;
        base fn atune::study::StudyBuilder::budget;
        base fn atune::study::StudyBuilder::storage;
        base fn atune::study::StudyBuilder::sampler;
        base fn atune::study::StudyBuilder::scheduler;
        base fn atune::study::StudyBuilder::seed_protocol;
        base fn atune::study::StudyBuilder::create;
        base fn atune::study::StudyBuilder::load;
        base type atune::study::StudyConfig;
        base fn atune::study::StudyConfig::new as fn(&'static str) -> atune::study::StudyConfig;
        base fn atune::study::StudyConfig::with_seed;
        base fn atune::study::StudyConfig::with_directions as fn(
            atune::study::StudyConfig,
            [atune::study::Direction; 1],
        ) -> atune::Result<atune::study::StudyConfig>;
        base fn atune::study::StudyConfig::with_space;
        base fn atune::study::StudyConfig::with_seed_protocol;
        base type atune::study::Budget;
        base fn atune::study::Budget::trials;
        base type atune::study::Direction;
        base variant atune::study::Direction::Minimize;
        base variant atune::study::Direction::Maximize;
        base type atune::study::FinalReport;
        base type atune::id::StudyId;
        base type atune::trial::FrozenTrial;
        base type atune::trial::TrialMeta;
        base type atune::trial::TrialState;
        base variant atune::trial::TrialState::Complete;
        base variant atune::trial::TrialState::Pruned;
        base variant atune::trial::TrialState::Failed;
        base type atune::Error;

        // The objective seam and in-trial reporting.
        base trait atune::objective::Objective;
        base type atune::objective::Outcome;
        base fn atune::objective::Outcome::new;
        base type atune::objective::TrialCtx;
        base fn atune::objective::TrialCtx::suggest;
        base fn atune::objective::TrialCtx::suggest_declared;
        base fn atune::objective::TrialCtx::report;
        base fn atune::objective::TrialCtx::record_checkpoint as fn(
            &mut atune::objective::TrialCtx<'static>,
            u64,
            String,
        ) -> atune::Result<()>;
        base fn atune::objective::TrialCtx::parent_checkpoint;
        base fn atune::objective::TrialCtx::parent_step;
        base fn atune::objective::TrialCtx::replicate_seed;
        base fn atune::objective::TrialCtx::replicate_index;
        base fn atune::objective::TrialCtx::meta;

        // The multi-seed protocol.
        base type atune::seed_protocol::SeedProtocol;
        base fn atune::seed_protocol::SeedProtocol::new;
        base fn atune::seed_protocol::SeedProtocol::with_tune_seeds;
        base fn atune::seed_protocol::SeedProtocol::with_test_seeds;
        base fn atune::seed_protocol::SeedProtocol::with_pairing;
        base fn atune::seed_protocol::SeedProtocol::with_aggregate;
        base type atune::seed_protocol::Pairing;
        base variant atune::seed_protocol::Pairing::Paired;
        base variant atune::seed_protocol::Pairing::Independent;
        base type atune::seed_protocol::Aggregate;
        base variant atune::seed_protocol::Aggregate::Mean;
        base variant atune::seed_protocol::Aggregate::Median;
        base variant atune::seed_protocol::Aggregate::Iqm;
        base variant atune::seed_protocol::Aggregate::MeanMinusStd;
        base type atune::seed_protocol::ReplicateFan;

        // Search spaces.
        base type atune::space::SpaceSchema;
        base type atune::space::Distribution;
        base type atune::space::ParamValue;
        base fn atune::space::ParamValue::as_f64;
        base fn atune::space::dsl::parse;
        base fn atune::space::dsl::parse_schema as fn(
            [(&'static str, &'static str); 1],
        ) -> atune::Result<atune::space::SpaceSchema>;

        // TPE, ASHA and PBT behind their seams.
        base trait atune::sampler::Sampler;
        base type atune::sampler::Tpe;
        base fn atune::sampler::Tpe::new;
        base trait atune::scheduler::Scheduler;
        base type atune::scheduler::AshaPruner;
        base fn atune::scheduler::AshaPruner::new;
        base type atune::scheduler::Pbt;
        base fn atune::scheduler::Pbt::new;
        base fn atune::scheduler::Pbt::with_bottom_fraction;
        base fn atune::scheduler::Pbt::with_top_fraction;

        // Storage: the seam, the spec-string front door and the two durable
        // backends.
        base trait atune::storage::Storage;
        base fn atune::open_storage;
        system type atune::storage::JournalStorage;
        system fn atune::storage::JournalStorage::open as fn(
            &'static std::path::Path,
        ) -> atune::Result<atune::storage::JournalStorage>;
        sqlite type atune::storage::SqliteStorage;
        sqlite fn atune::storage::SqliteStorage::open as fn(
            &'static std::path::Path,
        ) -> atune::Result<atune::storage::SqliteStorage>;

        // The subprocess executor and its environment handshake.
        system type atune::exec::Subprocess;
        system fn atune::exec::Subprocess::new;
        system fn atune::exec::Subprocess::timeout;
        system fn atune::exec::Subprocess::prune_exit_code;
        system fn atune::exec::Subprocess::export_params as fn(
            atune::exec::Subprocess,
            &'static str,
        ) -> atune::exec::Subprocess;
        system fn atune::exec::Subprocess::env as fn(
            atune::exec::Subprocess,
            &'static str,
            String,
        ) -> atune::exec::Subprocess;
        system fn atune::exec::Subprocess::deadline_env as fn(
            atune::exec::Subprocess,
            &'static str,
        ) -> atune::exec::Subprocess;
        system fn atune::exec::Subprocess::working_dir as fn(
            atune::exec::Subprocess,
            std::path::PathBuf,
        ) -> atune::exec::Subprocess;
        system fn atune::exec::Subprocess::run;
        system type atune::exec::CommandTemplate;
        system fn atune::exec::CommandTemplate::new as fn(
            &'static str,
            [&'static str; 2],
        ) -> atune::Result<atune::exec::CommandTemplate>;
        system const atune::exec::DEFAULT_PARAM_PREFIX;
        system const atune::exec::ENV_STUDY;
        system const atune::exec::ENV_TRIAL;
        system const atune::exec::ENV_TRIAL_NUMBER;
        system const atune::exec::ENV_SEED;
        system const atune::exec::ENV_CHECKPOINT;
        system const atune::exec::PRUNE_EXIT_CODE;
    }

    /// The fixture's first lines: the contract, its version and the format.
    const HEADER: &str = "\
# Oniro facade subset, version 1. One pinned item per line: <gate> <kind> <path>.
# Generated by crates/atune/tests/facade_contract.rs; regenerate with
# ATUNE_BLESS_FACADE_CONTRACT=1 cargo test -p atune --test facade_contract
";

    /// The fixture bytes the compile-time list renders to.
    pub(super) fn render() -> String {
        let mut out = String::from(HEADER);
        for item in ITEMS {
            out.push_str(item);
            out.push('\n');
        }
        out
    }
}

#[test]
fn the_oniro_facade_v1_items_resolve_and_match_the_checked_in_fixture() {
    // Compile-time half: every pinned path resolved, or this file did not build.
    oniro_facade::resolve();

    let mut seen = std::collections::BTreeSet::new();
    for item in oniro_facade::ITEMS {
        assert!(
            seen.insert(*item),
            "the Oniro facade contract pins {item} twice"
        );
    }

    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/oniro-facade-v1.txt");
    let produced = oniro_facade::render();
    if std::env::var_os("ATUNE_BLESS_FACADE_CONTRACT").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &produced).unwrap();
        return;
    }
    let golden = std::fs::read_to_string(&path)
        .expect("the Oniro facade fixture exists; regenerate with ATUNE_BLESS_FACADE_CONTRACT=1");
    assert!(
        produced == golden,
        "the Oniro facade contract v1 item list drifted from {}.\n\
         Removing or renaming an item is a breaking change and needs version 2 kept beside v1; \
         an addition is regenerated with ATUNE_BLESS_FACADE_CONTRACT=1.\n\
         produced:\n{produced}\ngolden:\n{golden}",
        path.display()
    );
}
