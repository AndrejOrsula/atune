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
//! and the rendered list must equal `tests/fixtures/oniro-facade-v2.txt` byte
//! for byte. Version 2 records the breaking constructor migration while
//! `oniro-facade-v1.txt` remains historical. Regenerate v2 from these
//! declarations with `ATUNE_BLESS_FACADE_CONTRACT=1 cargo test -p atune --test facade_contract`.

#![expect(clippy::unwrap_used, reason = "contract test helpers may unwrap")]
#![cfg_attr(
    feature = "system",
    expect(
        clippy::expect_used,
        reason = "the `system`-only storage helpers call `expect` on fixture setup"
    )
)]
#![allow(clippy::float_cmp, reason = "a contract test compares exact values")]
#![expect(
    clippy::cast_precision_loss,
    reason = "the mock objective casts tiny counters (seed % 11, a step budget) to f64; the values are far below f64's 2^52 exact-integer range, so no precision is lost"
)]

use atune::objective::{Outcome, TrialCtx};
use atune::sampler::{Dehb, Tpe};
use atune::scheduler::{AshaPruner, Pbt};
use atune::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune::space::{Distribution, Scale, SpaceSchema, dsl};
use atune::storage::{MemStorage, ParamWrite, Storage};
use atune::study::{Budget, Direction, Study, StudyConfig, StudyLoadOutcome, StudyLocator};
use atune::trial::{FrozenTrial, TrialState};
use atune::{Random, Sampler, Scheduler};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

mod support;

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

/// Public lifecycle entries use named Rust fields while retaining their
/// historical three-element tuple representation in serialized payloads.
#[test]
fn param_write_has_named_fields_and_keeps_its_tuple_serde_shape() {
    let write = ParamWrite {
        name: "lr".to_owned(),
        distribution: Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, None)
            .unwrap(),
        value: ParamValue::F64(0.25),
    };

    let encoded = serde_json::to_value(&write).unwrap();
    assert_eq!(
        encoded,
        serde_json::json!([
            "lr",
            { "Float": { "low": 0.0, "high": 1.0, "log": false, "step": null } },
            { "F64": 0.25 }
        ])
    );
    assert_eq!(
        serde_json::from_value::<ParamWrite>(encoded).unwrap(),
        write
    );

    let log = Distribution::try_new_with_float_options(0.1, 1.0, Scale::Log, None).unwrap();
    let stepped = Distribution::try_new_with_int_options(1, 9, Scale::Linear, 2).unwrap();
    assert!(matches!(log, Distribution::Float { log: true, .. }));
    assert!(matches!(
        stepped,
        Distribution::Int {
            log: false,
            step: 2,
            ..
        }
    ));
}

/// Every trial of a finished study, in trial-number order.
fn trials_of(study: &Study) -> Vec<FrozenTrial> {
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
    let scheduler: Arc<dyn Scheduler> = Arc::new(AshaPruner::try_new(4, 8, 2).unwrap());

    let study = Study::builder()
        .parallelism(1)
        .budget(Budget::new_with_trials(8))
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
            .step;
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
            trial.intermediates.last().unwrap().values[0]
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
        .budget(Budget::new_with_trials(4))
        .storage(atune::open_storage(":memory:").unwrap())
        .sampler(Arc::new(Tpe::new()))
        .create(cfg)
        .unwrap();

    // Count objective evaluations, to prove the fan really runs it k times.
    let calls = Arc::new(AtomicUsize::new(0));
    let objective = {
        let calls = Arc::clone(&calls);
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
        let [first, second, _] = fan.tune.as_slice() else {
            panic!("k=3 tune replicates");
        };
        assert_ne!(
            first.values[0], second.values[0],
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
    let best_number = report
        .best
        .expect("the study's honest answer is test-seed-ranked");
    assert!(report.best_entry().is_some());
    // Each re-evaluated trial now also carries its 5 test replicates.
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
    let pbt = Pbt::try_new(4)
        .unwrap()
        .with_bottom_fraction(0.5)
        .with_top_fraction(0.5);

    let study = Study::builder()
        .parallelism(1)
        .budget(Budget::new_with_trials(10))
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
        let first_step = child.intermediates.first().unwrap().step;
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
            .budget(Budget::new_with_trials(20))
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
    let univariate = Tpe::new()
        .with_multivariate(false)
        .with_discrete_kernels(false)
        .with_log_scoring(false)
        .with_linear_split(false)
        .with_optuna_bandwidth(false)
        .with_sharpening(false);
    let legacy_tpe = run(Arc::new(univariate), "sampler-tpe-legacy");
    let random = run(Arc::new(Random::new()), "sampler-random");
    let dehb = run(Arc::new(Dehb::try_new(1, 27).unwrap()), "sampler-dehb");

    // The earlier default keeps its pin; the default, with half the 20-trial
    // budget spent on startup, must still close in on the peak and beat Random.
    assert!(
        legacy_tpe > 499.0,
        "the earlier Tpe default should approach the bowl peak, got {legacy_tpe}"
    );
    assert!(tpe > 497.0, "Tpe should approach the bowl peak, got {tpe}");
    assert!(tpe > random, "Tpe ({tpe}) should beat Random ({random})");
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

use atune::id::WorkerId;
use atune::sampler::SamplerState;
use atune::space::{Assignment, ParamValue};
use atune::storage;
use atune::study::{FinalReport, StudyView};
use atune::trial::TrialMeta;
use std::path::Path;
use std::{env, fs, io};
#[cfg(feature = "system")]
use support::TempDir;

/// Runs four trials of a rung-reporting, checkpoint-recording objective on the
/// backend `open` creates at `file`, drops every handle, reopens the same file
/// through [`atune::open_storage`], and resumes the study to eight trials.
#[cfg(feature = "system")]
fn a_durable_study_resumes_from_a_reopened_backend(
    file: &str,
    open: impl FnOnce(&Path) -> Arc<dyn Storage>,
) {
    const RUNGS: [u64; 3] = [4, 8, 12];
    let spec = "loguniform(3e-4, 3e-3)";
    let temp = TempDir::new(file);
    let path = temp.path().join(file);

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
    let scheduler = || -> Arc<dyn Scheduler> { Arc::new(AshaPruner::try_new(4, 8, 2).unwrap()) };

    let (id, first_session) = {
        let study = Study::builder()
            .parallelism(1)
            .budget(Budget::new_with_trials(4))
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
        .budget(Budget::new_with_trials(8))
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
        Arc::new(JournalStorage::try_new(path).unwrap())
    });
}

#[cfg(feature = "sqlite")]
#[test]
fn a_sqlite_study_resumes_through_the_facade() {
    use atune::storage::SqliteStorage;
    a_durable_study_resumes_from_a_reopened_backend("study.db", |path| {
        Arc::new(SqliteStorage::try_new(path).unwrap())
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
    let script = temp.path().join("trial.sh");
    fs::write(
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

    #[expect(
        clippy::literal_string_with_formatting_args,
        reason = "`{x}` is a command-template placeholder, not a format argument"
    )]
    let template = CommandTemplate::try_new("/bin/sh", [script.to_str().unwrap(), "{x}"]).unwrap();
    let executor = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX)
        .env("CHILD_RUN_ROOT", "runs")
        .deadline_env("CHILD_DEADLINE_MS")
        .working_dir(temp.path())
        .timeout(Duration::from_mins(1));

    let storage = JournalStorage::try_new(temp.path().join("subprocess.atj")).unwrap();
    let study = Study::builder()
        .parallelism(1)
        .budget(Budget::new_with_trials(3))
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
        let x = trial.params.get("x").and_then(ParamValue::as_f64).unwrap();
        assert_eq!(trial.single_objective_value(), Some(x));
        let number = trial.number.get();
        assert!(temp.path().join(format!("marker-{number}")).exists());
        let reference = study.latest_checkpoint(trial.id).unwrap().unwrap();
        let seed = reference
            .strip_prefix(&format!("runs/t{number}-s"))
            .expect("the checkpoint reference the child printed");
        seed.parse::<u64>().expect("the child saw a numeric seed");
    }

    // A custom prune code is honored through `optimize_with`, which takes the
    // executor as an ordinary objective.
    let prune = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new("/bin/sh", ["-c", "exit 7"]).unwrap(),
    )
    .unwrap()
    .prune_exit_code(7);
    let study = Study::builder()
        .budget(Budget::new_with_trials(2))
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
// 8. The Oniro facade contract, version 2: the pinned facade item list and its fixture.
// ---------------------------------------------------------------------------

/// The Oniro facade contract version 2 pins, one per line, as
/// `<gate> <kind> <path>`.
///
/// `gate` is the feature an item needs (`base` for none); `kind` is `type`,
/// `trait`, `fn` (free function or method), `const` or `variant`. Each entry
/// expands to one compile-time check that resolves the path in its namespace
/// (`as <type>` names one concrete instantiation of a generic function), so
/// a renamed, moved or removed item fails to compile here, and the rendered
/// list is what the fixture records.
#[expect(
    clippy::absolute_paths,
    reason = "the Oniro facade contract pins every item by its full facade path"
)]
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
        (@gate pb2 $($check:tt)*) => {
            #[cfg(feature = "pb2")]
            { pinned!(@kind $($check)*); }
        };
        (@kind type [$($path:tt)+]) => { let _ = ::core::marker::PhantomData::<$($path)+>; };
        (@kind trait [$($path:tt)+]) => {
            let _: ::core::option::Option<&dyn $($path)+> = ::core::option::Option::None;
        };
        (@kind fn [$($path:tt)+] as $sig:ty) => { let _: $sig = $($path)+; };
        (@kind fn [$($path:tt)+]) => { let _ = $($path)+; };
        (@kind const [$($path:tt)+]) => { let _ = $($path)+; };
        (@kind variant [$($path:tt)+] as $ty:ty) => {
            let _ = |value: &$ty| matches!(value, $($path)+ { .. });
        };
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
        base type atune::checkpoint::TrialCheckpoints;
        base fn atune::checkpoint::TrialCheckpoints::latest_for;
        base fn atune::study::Study::view;
        base fn atune::study::Study::seed_protocol;
        base fn atune::study::Study::trial_constraints;
        base fn atune::study::Study::stop_handle;
        base type atune::study::StudyBuilder;
        base fn atune::study::StudyBuilder::parallelism;
        base fn atune::study::StudyBuilder::budget;
        base fn atune::study::StudyBuilder::storage;
        base fn atune::study::StudyBuilder::sampler;
        base fn atune::study::StudyBuilder::scheduler;
        base fn atune::study::StudyBuilder::seed_protocol;
        base fn atune::study::StudyBuilder::create;
        base fn atune::study::StudyBuilder::load;
        base fn atune::study::StudyBuilder::policy;
        base fn atune::study::StudyBuilder::target_value;
        base fn atune::study::StudyBuilder::fan_sync_steps as fn(
            atune::study::StudyBuilder,
            [u64; 1],
        ) -> atune::study::StudyBuilder;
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
        base fn atune::study::Budget::new;
        base fn atune::study::Budget::new_with_trials;
        base fn atune::study::Budget::with_fidelity_units;
        base fn atune::study::Budget::with_deadline_millis;
        base type atune::study::Direction;
        base variant atune::study::Direction::Minimize;
        base variant atune::study::Direction::Maximize;
        base type atune::study::FinalReport;
        base fn atune::study::FinalReport::best_changed_under_test;
        base type atune::study::ReevalEntry;
        base type atune::study::StudyView;
        base fn atune::study::StudyView::all;
        base fn atune::study::StudyView::completed;
        base type atune::study::StudyLocator;
        base fn atune::study::StudyLocator::new;
        base fn atune::study::StudyLocator::find_by_name;
        base type atune::study::StudyLoadOutcome;
        base variant atune::study::StudyLoadOutcome::Loaded;
        base variant atune::study::StudyLoadOutcome::NotFound;
        base variant atune::study::StudyLoadOutcome::Conflict;
        base type atune::study::StopHandle;
        base fn atune::study::StopHandle::new;
        base fn atune::study::StopHandle::stop;
        base fn atune::study::StopHandle::is_stopped;
        base type atune::id::StudyId;
        base type atune::id::TrialId;
        base type atune::id::TrialNumber;
        base fn atune::id::TrialNumber::get;
        base type atune::id::WorkerId;
        base fn atune::id::WorkerId::new;
        base type atune::trial::FrozenTrial;
        base type atune::trial::TrialMeta;
        base type atune::trial::TrialState;
        base variant atune::trial::TrialState::Complete;
        base variant atune::trial::TrialState::Pruned;
        base variant atune::trial::TrialState::Failed;
        base variant atune::trial::TrialState::Waiting;
        base variant atune::trial::TrialState::Running;
        base variant atune::trial::TrialState::Paused;
        base type atune::Error;
        base fn atune::Error::objective as fn(std::io::Error) -> atune::Error;
        base variant atune::Error::Incompatible as atune::Error;
        base variant atune::Error::SpaceExhausted;
        base variant atune::Error::Unsupported;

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
        base fn atune::objective::TrialCtx::restart;
        base fn atune::objective::TrialCtx::evaluation;
        base fn atune::objective::TrialCtx::recipe;
        base fn atune::objective::TrialCtx::replicate_seed;
        base fn atune::objective::TrialCtx::replicate_index;
        base fn atune::objective::TrialCtx::meta;
        base fn atune::objective::TrialCtx::distribution;
        base fn atune::objective::TrialCtx::record_constraints;
        base fn atune::objective::Objective::evaluate as fn(
            &'static dyn atune::objective::Objective,
            &mut atune::objective::TrialCtx<'static>,
        ) -> atune::Result<atune::objective::Outcome>;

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
        base fn atune::seed_protocol::SeedProtocol::test_seeds;
        base fn atune::seed_protocol::SeedProtocol::test_seed;
        base fn atune::seed_protocol::SeedProtocol::aggregate;
        base fn atune::seed_protocol::Aggregate::apply;
        base type atune::seed_protocol::ReplicateFan;

        // Search spaces.
        base type atune::space::SpaceSchema;
        base type atune::space::Distribution;
        base fn atune::space::Distribution::try_new_with_float_options;
        base fn atune::space::Distribution::try_new_with_int_options;
        base type atune::space::Scale;
        base variant atune::space::Scale::Linear;
        base variant atune::space::Scale::Log;
        base type atune::space::ParamValue;
        base fn atune::space::ParamValue::as_f64;
        base fn atune::space::dsl::parse;
        base type atune::space::dsl::NamedDistribution;
        base fn atune::space::dsl::parse_named as fn(
            &'static str,
        ) -> atune::Result<atune::space::dsl::NamedDistribution>;
        base type atune::space::dsl::GrowingDistribution;
        base fn atune::space::dsl::parse_growing as fn(
            &'static str,
        ) -> atune::Result<atune::space::dsl::GrowingDistribution>;
        base type atune::space::dsl::GrowingSchema;
        base fn atune::space::dsl::parse_schema as fn(
            [(&'static str, &'static str); 1],
        ) -> atune::Result<atune::space::SpaceSchema>;
        base fn atune::space::dsl::parse_schema_growing as fn(
            [(&'static str, &'static str); 1],
        ) -> crate::GrowingSchema;
        base fn atune::space::dsl::parse_schema_lines_growing as fn(
            [&'static str; 1],
        ) -> crate::GrowingSchema;
        base fn atune::space::SpaceSchema::names;
        base fn atune::space::SpaceSchema::contains;
        base fn atune::space::SpaceSchema::distribution;
        base type atune::space::ParamSpec;
        base fn atune::space::ParamSpec::name;
        base fn atune::space::ParamSpec::distribution;
        base type atune::space::SpacePolicy;
        base fn atune::space::SpacePolicy::is_empty;
        base type atune::space::Assignment;
        base fn atune::space::Distribution::is_single_valued;
        base variant atune::space::Distribution::Float as atune::space::Distribution;
        base variant atune::space::Distribution::Int as atune::space::Distribution;
        base variant atune::space::Distribution::Cat as atune::space::Distribution;
        base variant atune::space::Distribution::Bool;
        base type atune::space::CatChoices;
        base fn atune::space::CatChoices::label;
        base variant atune::space::ParamValue::F64;
        base variant atune::space::ParamValue::I64;
        base variant atune::space::ParamValue::Cat;
        base variant atune::space::ParamValue::Bool;

        // TPE, ASHA and PBT behind their seams.
        base trait atune::sampler::Sampler;
        base type atune::sampler::Tpe;
        base fn atune::sampler::Tpe::new;
        base fn atune::sampler::Tpe::with_constraints;
        base type atune::sampler::Random;
        base fn atune::sampler::Random::new;
        base type atune::sampler::Dehb;
        base fn atune::sampler::Dehb::try_new;
        base fn atune::sampler::Dehb::try_new_with_eta;
        base fn atune::sampler::Dehb::target_fidelity;
        base type atune::sampler::SamplerState;
        base fn atune::sampler::Sampler::infer_relative_space as fn(
            &'static dyn atune::sampler::Sampler,
            &atune::study::StudyView,
        ) -> atune::Result<atune::space::SpaceSchema>;
        base fn atune::sampler::Sampler::sample_relative as fn(
            &'static dyn atune::sampler::Sampler,
            &atune::study::StudyView,
            &atune::trial::TrialMeta,
            &atune::space::SpaceSchema,
        ) -> atune::Result<atune::space::Assignment>;
        base fn atune::sampler::Sampler::sample_independent as fn(
            &'static dyn atune::sampler::Sampler,
            &atune::study::StudyView,
            &atune::trial::TrialMeta,
            &str,
            &atune::space::Distribution,
        ) -> atune::Result<atune::space::ParamValue>;
        base fn atune::sampler::Sampler::after_trial as fn(
            &'static dyn atune::sampler::Sampler,
            &atune::study::StudyView,
            &atune::trial::FrozenTrial,
        ) -> atune::Result<()>;
        base fn atune::sampler::Sampler::state as fn(
            &'static dyn atune::sampler::Sampler,
        ) -> atune::Result<Option<atune::sampler::SamplerState>>;
        base fn atune::sampler::Sampler::snapshots_space as fn(
            &'static dyn atune::sampler::Sampler,
        ) -> bool;
        base fn atune::sampler::Sampler::reads_constraints as fn(
            &'static dyn atune::sampler::Sampler,
        ) -> bool;
        base fn atune::sampler::Sampler::restore_state as fn(
            &'static dyn atune::sampler::Sampler,
            &atune::sampler::SamplerState,
        ) -> atune::Result<()>;
        base fn atune::sampler::Sampler::reseed as fn(&'static dyn atune::sampler::Sampler, u64);
        base trait atune::scheduler::Scheduler;
        base type atune::scheduler::AshaPruner;
        base fn atune::scheduler::AshaPruner::try_new;
        base fn atune::scheduler::AshaPruner::ladder;
        base type atune::scheduler::RungLadder;
        base fn atune::scheduler::RungLadder::rungs;
        base type atune::scheduler::Pbt;
        base fn atune::scheduler::Pbt::try_new;
        base fn atune::scheduler::Pbt::with_bottom_fraction;
        base fn atune::scheduler::Pbt::with_top_fraction;
        base fn atune::scheduler::Pbt::with_frozen as fn(
            atune::scheduler::Pbt,
            [&'static str; 1],
        ) -> atune::scheduler::Pbt;
        base fn atune::scheduler::Pbt::with_horizon;
        base fn atune::scheduler::Pbt::with_tie_break;
        base type atune::scheduler::TieBreak;
        base variant atune::scheduler::TieBreak::Strict;
        base variant atune::scheduler::TieBreak::Seeded;
        base fn atune::scheduler::Pbt::with_restart;
        base type atune::scheduler::RestartMode;
        base variant atune::scheduler::RestartMode::Fresh;
        base variant atune::scheduler::RestartMode::ShrinkPerturb as atune::scheduler::RestartMode;
        base fn atune::scheduler::RestartMode::try_new_with_shrink_perturb;

        // Fork provenance and the recipe export.
        base type atune::study::ForkOrigin;
        base type atune::study::Restart;
        base fn atune::study::Study::recipe;
        base type atune::study::Recipe;
        base fn atune::study::Recipe::to_json;
        base fn atune::study::Recipe::params_at;

        // Final-stage estimands, their stored records, and the resource
        // ledger.
        base fn atune::study::Study::evaluate_checkpoints as fn(
            &atune::study::Study,
            ClosureObjective,
            usize,
        ) -> atune::Result<atune::study::FinalReport>;
        base fn atune::study::Study::evaluate_checkpoints_with;
        base fn atune::study::Study::replay_recipes as fn(
            &atune::study::Study,
            ClosureObjective,
            usize,
        ) -> atune::Result<atune::study::FinalReport>;
        base fn atune::study::Study::replay_recipes_with;
        base type atune::study::Evaluation;
        base variant atune::study::Evaluation::Checkpoint;
        base variant atune::study::Evaluation::Recipe;
        base fn atune::study::Evaluation::name;
        base const atune::study::ESTIMATE_BLOB_KIND;
        base const atune::study::ESTIMATE_BLOB_VERSION;
        base type atune::study::TrialEstimates;
        base fn atune::study::TrialEstimates::get;
        base fn atune::study::TrialEstimates::records;
        base type atune::study::EstimateRecord;
        base type atune::study::EstimateSource;
        base variant atune::study::EstimateSource::Checkpoint as atune::study::EstimateSource;
        base variant atune::study::EstimateSource::Recipe as atune::study::EstimateSource;
        base fn atune::study::StudySnapshot::estimate;
        base fn atune::study::Study::resource_ledger;
        base fn atune::study::StudySnapshot::resource_ledger;
        base type atune::study::ResourceLedger;
        base type atune::study::LedgerEntry;
        base type atune::study::LedgerEvaluation;
        base type atune::study::EvaluationStage;
        base variant atune::study::EvaluationStage::Configuration;
        base variant atune::study::EvaluationStage::Estimate;
        base fn atune::study::EvaluationStage::name;

        // Storage: the seam, the spec-string front door and the two durable
        // backends.
        base trait atune::storage::Storage;
        base type atune::storage::ParamWrite;
        base type atune::storage::FencedMutation;
        base fn atune::open_storage;
        base type atune::storage::FailoverPolicy;
        base fn atune::storage::FailoverPolicy::new;
        base fn atune::storage::FailoverPolicy::with_exclusive_owner;
        base fn atune::storage::fail_over_stale;
        system type atune::storage::JournalStorage;
        system fn atune::storage::JournalStorage::try_new as fn(
            &'static std::path::Path,
        ) -> atune::Result<atune::storage::JournalStorage>;
        sqlite type atune::storage::SqliteStorage;
        sqlite fn atune::storage::SqliteStorage::try_new as fn(
            &'static std::path::Path,
        ) -> atune::Result<atune::storage::SqliteStorage>;

        // The subprocess executor and its environment handshake.
        system type atune::exec::Subprocess;
        system fn atune::exec::Subprocess::try_new;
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
        system fn atune::exec::CommandTemplate::try_new as fn(
            &'static str,
            [&'static str; 2],
        ) -> atune::Result<atune::exec::CommandTemplate>;
        system const atune::exec::DEFAULT_PARAM_PREFIX;
        system const atune::exec::ENV_STUDY;
        system const atune::exec::ENV_TRIAL;
        system const atune::exec::ENV_TRIAL_NUMBER;
        system const atune::exec::ENV_SEED;
        system const atune::exec::ENV_CHECKPOINT;
        system const atune::exec::ENV_RESTART_MODE;
        system const atune::exec::ENV_RESTART_SEED;
        system const atune::exec::ENV_RESTART_SHRINK;
        system const atune::exec::ENV_RESTART_NOISE;
        system const atune::exec::ENV_EVALUATE;
        system const atune::exec::ENV_RECIPE;
        system const atune::exec::PRUNE_EXIT_CODE;

        // Added to the v1 Oniro facade contract as an additive change: what `oniro_tuning`
        // already calls outside the original lines — direct schema construction, the
        // ask/tell entry, trial attributes, opaque state, and the in-run
        // population behind `pb2`. These entries are retained in v2, with the
        // fallible constructor names updated below.
        base fn atune::space::SpaceSchema::try_new as fn(
            Vec<atune::space::ParamSpec>,
        ) -> atune::Result<atune::space::SpaceSchema>;
        base fn atune::space::ParamSpec::try_new as fn(
            &'static str,
            atune::space::Distribution,
        ) -> atune::Result<atune::space::ParamSpec>;
        base fn atune::space::Distribution::try_new_with_log_float;
        base fn atune::space::Distribution::try_new_with_int;
        base fn atune::study::Study::ask;
        base fn atune::objective::TrialCtx::set_user_attr as fn(
            &mut atune::objective::TrialCtx<'static>,
            &'static str,
            serde_json::Value,
        ) -> atune::Result<()>;
        base type atune::storage::StateBlob;
        pb2 type atune::scheduler::Pb2;
        pb2 fn atune::scheduler::Pb2::try_new;
        pb2 type atune::pb2::InRunPopulation;
        pb2 fn atune::pb2::InRunPopulation::builder;
        pb2 fn atune::pb2::InRunPopulation::members;
        pb2 fn atune::pb2::InRunPopulation::params;
        pb2 fn atune::pb2::InRunPopulation::lineage;
        pb2 fn atune::pb2::InRunPopulation::best;
        pb2 fn atune::pb2::InRunPopulation::report;
        pb2 fn atune::pb2::InRunPopulation::decide;
        pb2 fn atune::pb2::InRunPopulation::snapshot;
        pb2 fn atune::pb2::InRunPopulation::restore;
        pb2 type atune::pb2::InRunPopulationBuilder;
        pb2 fn atune::pb2::InRunPopulationBuilder::seed;
        pb2 fn atune::pb2::InRunPopulationBuilder::explore;
        pb2 fn atune::pb2::InRunPopulationBuilder::build;
        pb2 type atune::pb2::Explore;
        pb2 variant atune::pb2::Explore::Perturb;
        pb2 variant atune::pb2::Explore::Pb2;
        pb2 type atune::pb2::Exploit;

        // Added as an additive change: the typed "may have committed"
        // error; `Error` being `#[non_exhaustive]` allowed it to be added to v1.
        base variant atune::Error::OutcomeUncertain;
    }

    /// The fixture's first lines: the contract, its version and the format.
    const HEADER: &str = "\
# Oniro facade subset, version 2. One pinned item per line: <gate> <kind> <path>.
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
fn the_oniro_facade_v2_items_resolve_and_match_the_checked_in_fixture() {
    // Compile-time half: every pinned path resolved, or this file did not build.
    oniro_facade::resolve();

    let mut seen = BTreeSet::new();
    for item in oniro_facade::ITEMS {
        assert!(
            seen.insert(*item),
            "the Oniro facade contract pins {item} twice"
        );
    }

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/oniro-facade-v2.txt");
    let produced = oniro_facade::render();
    if bless_requested() {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, &produced).unwrap();
        return;
    }
    let golden = fs::read_to_string(&path)
        .expect("the Oniro facade fixture exists; regenerate with ATUNE_BLESS_FACADE_CONTRACT=1");
    assert!(
        produced == golden,
        "the Oniro facade contract v2 item list drifted from {}.\n\
         Keep v1 historical and migrate Oniro before pinning v2; do not add old-name compatibility shims. \
         an addition is regenerated with ATUNE_BLESS_FACADE_CONTRACT=1.\n\
         produced:\n{produced}\ngolden:\n{golden}",
        path.display()
    );
}

// ---------------------------------------------------------------------------
// Oniro facade contract v2 additions: drive the paths Oniro's consumer adopted after the first
// fixture — locator-based create-or-load, growing spaces, constraints, the
// forwarding sampler shape, failover, and the reevaluation report — through
// the facade only.
// ---------------------------------------------------------------------------

/// A sampler that forwards every method, as a consumer's cancellable wrapper
/// does; it pins the `Sampler` method shapes by implementing them.
struct Forward(Arc<dyn Sampler>);

impl Sampler for Forward {
    fn infer_relative_space(&self, study: &StudyView) -> atune::Result<SpaceSchema> {
        self.0.infer_relative_space(study)
    }
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> atune::Result<Assignment> {
        self.0.sample_relative(study, trial, space)
    }
    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> atune::Result<ParamValue> {
        self.0.sample_independent(study, trial, name, dist)
    }
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> atune::Result<()> {
        self.0.after_trial(study, trial)
    }
    fn state(&self) -> atune::Result<Option<SamplerState>> {
        self.0.state()
    }
    fn snapshots_space(&self) -> bool {
        self.0.snapshots_space()
    }
    fn reads_constraints(&self) -> bool {
        self.0.reads_constraints()
    }
    fn restore_state(&self, blob: &SamplerState) -> atune::Result<()> {
        self.0.restore_state(blob)
    }
    fn reseed(&self, seed: u64) {
        self.0.reseed(seed);
    }
}

/// What either growing-schema parser returns.
type GrowingSchema = atune::Result<dsl::GrowingSchema>;

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end walk through every v2 addition reads best in order"
)]
fn the_oniro_facade_v2_additions_drive_a_located_constrained_study() {
    use atune::id::WorkerId;
    use atune::space::ParamValue;
    use atune::storage::FailoverPolicy;

    let named = dsl::parse_named("lr = loguniform(1e-4, 1e-1)").unwrap();
    assert_eq!(named.name, "lr");
    assert!(matches!(named.distribution, Distribution::Float { .. }));

    let parsed_growth = dsl::parse_growing("loguniform(1e-4, 1e-1, open=up)").unwrap();
    assert!(matches!(
        parsed_growth.distribution,
        Distribution::Float { .. }
    ));
    assert!(parsed_growth.open.is_some());

    let growing = dsl::parse_schema_growing([
        ("lr", "loguniform(1e-4, 1e-1, open=up)"),
        ("opt", "choice(adam, sgd)"),
        ("fixed", "int(3, 3)"),
    ])
    .unwrap();
    let dsl::GrowingSchema { schema, policy, .. } = growing;
    assert!(!policy.is_empty());
    assert_eq!(schema.names().collect::<Vec<_>>(), ["lr", "opt", "fixed"]);
    assert!(schema.contains("lr") && !schema.contains("missing"));
    assert_schema_specs(&schema);
    let opt = schema.distribution("opt").unwrap();
    let Distribution::Cat { choices } = opt else {
        panic!("choice() is categorical, got {opt:?}");
    };
    assert_eq!(choices.label(1), Some("sgd"));
    assert!(matches!(
        schema.distribution("lr"),
        Some(Distribution::Float { .. })
    ));
    assert!(matches!(
        schema.distribution("fixed"),
        Some(Distribution::Int { low: 3, .. })
    ));

    let line_schema =
        dsl::parse_schema_lines_growing(["lr = loguniform(1e-4, 1e-1, open=up)"]).unwrap();
    assert_eq!(line_schema.schema.names().collect::<Vec<_>>(), ["lr"]);
    assert!(!line_schema.policy.is_empty());

    let protocol = SeedProtocol::new()
        .with_tune_seeds(2)
        .with_test_seeds(2)
        .with_pairing(Pairing::Paired)
        .with_aggregate(Aggregate::Mean);
    assert_seed_protocol(&protocol);
    let held_out = protocol.test_seed(3, 0, 1);

    let storage: Arc<dyn Storage> = atune::open_storage(":memory:").unwrap();
    let builder = || {
        Study::builder()
            .parallelism(1)
            .budget(
                Budget::new_with_trials(4)
                    .with_fidelity_units(1_000)
                    .with_deadline_millis(u64::MAX),
            )
            .storage(Arc::clone(&storage))
            .sampler(Arc::new(Forward(Arc::new(Random::new()))))
            .policy(policy.clone())
    };
    let study = match StudyLocator::new(&*storage)
        .find_by_name("oniro-additions")
        .unwrap()
    {
        StudyLoadOutcome::NotFound => builder()
            .create(
                StudyConfig::new("oniro-additions")
                    .with_seed(3)
                    .with_directions([Direction::Maximize])
                    .unwrap()
                    .with_space(schema)
                    .with_seed_protocol(protocol),
            )
            .unwrap(),
        other => panic!("a fresh storage has no study, got {other:?}"),
    };
    assert_eq!(study.seed_protocol(), protocol);

    let objective = move |ctx: &mut TrialCtx<'_>| -> atune::Result<Outcome> {
        // An open parameter's range lives in the policy, so it is suggested
        // by name.
        let lr = ctx.suggest_declared("lr")?.as_f64().unwrap();
        // The distribution the value was drawn under is now on record.
        ctx.distribution("lr")
            .ok_or_else(|| atune::Error::Incompatible {
                param: "lr".into(),
                reason: "no recorded distribution".into(),
            })?;
        let on_test = ctx.replicate_seed() == held_out;
        ctx.record_constraints(&[if on_test { 1.0 } else { -1.0 }])?;
        Ok(bowl(lr).into())
    };
    study.optimize(objective).unwrap();

    // Create-or-load finds the study by name and resumes it.
    let StudyLoadOutcome::Loaded(id) = StudyLocator::new(&*storage)
        .find_by_name("oniro-additions")
        .unwrap()
    else {
        panic!("the study is now catalogued");
    };
    assert_eq!(id, study.id());
    let resumed = builder().load(id).unwrap();
    let view = resumed.view().unwrap();
    assert_completed_trials(&resumed, &view);

    // The held-out stage reranks on test constraints and reports per entry.
    let report = resumed.reevaluate(objective, 4).unwrap();
    let [_, _, _, _] = report.entries.as_slice() else {
        panic!("expected exactly four report entries");
    };
    assert_reevaluation_report(&report);

    // Failover runs, or reports a typed capability gap.
    let failover = FailoverPolicy::new(1, WorkerId::new(u64::MAX));
    match storage::fail_over_stale(&*storage, id, 0, &failover) {
        Ok(_) | Err(atune::Error::Unsupported(_)) => {}
        Err(other) => panic!("unexpected failover error: {other}"),
    }

    // The other adopted constructors, error paths, and accessors.
    let dehb = Dehb::try_new_with_eta(1, 9, 3).unwrap();
    // Nothing has been sampled, so no trial has a pending job.
    assert_eq!(dehb.target_fidelity(0).unwrap(), None);
    let asha = AshaPruner::try_new(4, 16, 2).unwrap();
    assert_eq!(asha.ladder().rungs(), [4, 8]);
    let _ = Pbt::try_new(5).unwrap().with_frozen(["width"]);
    // Constraint-aware TPE asks for hydrated views, and a forwarder passes
    // the request on.
    assert!(Forward(Arc::new(Tpe::new().with_constraints(true))).reads_constraints());
    assert!(!Forward(Arc::new(Tpe::new())).reads_constraints());
    let failed = atune::Error::objective(io::Error::other("boom"));
    assert!(failed.to_string().contains("boom"));
    assert!(matches!(
        atune::Error::SpaceExhausted,
        atune::Error::SpaceExhausted
    ));
    let _ = (
        TrialState::Waiting,
        TrialState::Running,
        TrialState::Paused,
        ParamValue::I64(1),
        ParamValue::Cat(0),
        ParamValue::Bool(true),
        Distribution::Bool,
    );
}

fn assert_reevaluation_report(report: &FinalReport) {
    for entry in &report.entries {
        assert!(entry.number.get() < 4);
        assert!(entry.tune_value.is_finite() && entry.test_value.is_finite());
        assert!(entry.overfit_gap.is_finite());
    }
    // Every candidate violates on a held-out seed and ties on violation, so
    // the earliest tune-ranked entry stays the best.
    assert_eq!(report.best, Some(report.entries[0].number));
    assert!(!report.best_changed_under_test());
}

fn assert_completed_trials(resumed: &Study, view: &StudyView) {
    assert_eq!(view.all().count(), 4);
    assert_eq!(view.completed().count(), 4);
    for trial in view.completed() {
        assert_eq!(trial.state, TrialState::Complete);
        assert!(trial.number.get() < 4);
        assert!(matches!(trial.params.get("lr"), Some(ParamValue::F64(_))));
        assert!(trial.distributions.contains_key("lr"));
        assert_eq!(trial.values.as_ref().map(Vec::len), Some(1));
        assert_eq!(
            trial.intermediates,
            Vec::new(),
            "completed trials do not retain intermediate values"
        );
        assert_eq!(
            resumed.trial_constraints(trial.id).unwrap().as_deref(),
            Some(&[-1.0][..])
        );
    }
}

fn assert_schema_specs(schema: &SpaceSchema) {
    for spec in schema {
        let single = spec.distribution().is_single_valued();
        assert_eq!(single, spec.name() == "fixed", "{}", spec.name());
    }
}

fn assert_seed_protocol(protocol: &SeedProtocol) {
    assert_eq!(protocol.test_seeds(), 2);
    assert_eq!(protocol.aggregate().apply(&[1.0, 3.0]).unwrap(), 2.0);
}

// The v2 additions from the later producer-queue rows: stop handle, target
// value, PBT horizon and seeded ties, exclusive-owner failover, and fan sync
// steps.
#[test]
fn the_oniro_facade_v2_later_additions_are_usable() {
    use atune::scheduler::TieBreak;
    use atune::storage::FailoverPolicy;
    use atune::study::StopHandle;

    let study = Study::builder()
        .target_value(0.5)
        .budget(Budget::new_with_trials(50))
        .create(StudyConfig::new("later-additions").with_seed(1))
        .unwrap();
    study
        .optimize(|ctx| Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into()))
        .unwrap();
    // The target stopped the search early, at a best value of at most 0.5.
    let best = study.best_trial().unwrap().unwrap();
    assert!(best.single_objective_value().unwrap() <= 0.5);
    assert!(study.trial_count().unwrap() < 50);

    let stop = study.stop_handle();
    stop.stop();
    assert!(stop.is_stopped());
    assert!(study.ask().unwrap().is_none());
    assert!(!StopHandle::new().is_stopped());

    let pbt = Pbt::try_new(4)
        .unwrap()
        .with_horizon(12)
        .with_tie_break(TieBreak::Seeded);
    assert_eq!(pbt.horizon(), Some(12));
    assert_eq!(pbt.tie_break(), TieBreak::Seeded);
    assert_eq!(TieBreak::default(), TieBreak::Strict);

    let policy = FailoverPolicy::new(0, WorkerId::new(1)).with_exclusive_owner(true);
    assert!(policy.exclusive_owner());

    // Fan sync steps need a fan wider than one seed.
    let narrow = Study::builder()
        .fan_sync_steps([10])
        .create(StudyConfig::new("narrow"));
    assert!(matches!(narrow, Err(atune::Error::Conflict(_))));
}

/// Oniro's in-run population path (`oniro_tuning::population`) through the
/// facade only: build with a seed and an explore rule, report every member,
/// decide, destructure each exploit exhaustively, and round-trip the snapshot
/// through `serde_json::Value`, which is how Oniro's checkpoint stores it. The
/// exhaustive `Exploit` pattern pins the struct's field set, which the
/// fixture's one-line-per-path format cannot express.
#[cfg(feature = "pb2")]
#[test]
fn the_in_run_population_round_trips_through_the_facade_as_oniro_uses_it() {
    use atune::pb2::{Exploit, Explore, Feasibility, InRunPopulation};
    use atune::space::ParamSpec;
    use atune::storage::StateBlob;

    let schema = SpaceSchema::try_new([
        ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("batch", Distribution::try_new_with_int(16, 256).unwrap()).unwrap(),
    ])
    .unwrap();
    let build = |explore| {
        InRunPopulation::builder(schema.clone(), 4)
            .seed(7)
            .explore(explore)
            .build()
            .unwrap()
    };
    for explore in [Explore::Perturb, Explore::Pb2] {
        let mut population = build(explore);
        assert_eq!(population.members(), 4);
        let mut exploits = Vec::new();
        for round in 1..=8_u32 {
            for member in 0..population.members() {
                let fitness = f64::from(round) * (member as f64 + 1.0);
                population
                    .report(member, f64::from(round), fitness, Feasibility::Feasible)
                    .unwrap();
            }
            exploits.extend(population.decide().unwrap());
        }
        assert!(
            !exploits.is_empty(),
            "{explore:?}: a spread of fitness over eight rounds must exploit"
        );
        for Exploit {
            recipient,
            donor,
            params,
            ..
        } in &exploits
        {
            assert_ne!(
                recipient, donor,
                "{explore:?}: a member never copies itself"
            );
            for name in ["lr", "batch"] {
                assert!(
                    params.get(name).is_some(),
                    "{explore:?}: an exploit assigns every axis, {name} included"
                );
            }
        }

        let value = serde_json::to_value(population.snapshot().unwrap()).unwrap();
        let blob: StateBlob = serde_json::from_value(value).unwrap();
        let mut restored = build(explore);
        restored.restore(&blob).unwrap();
        assert_eq!(restored.best(), population.best(), "{explore:?}");
        for member in 0..population.members() {
            assert_eq!(restored.params(member), population.params(member));
            assert_eq!(restored.lineage(member), population.lineage(member));
        }
        assert_eq!(
            restored.decide().unwrap(),
            population.decide().unwrap(),
            "{explore:?}: a restored population decides exactly as the original"
        );
    }
}

/// The switch that rewrites this file's golden: set it to `1`.
const BLESS_FACADE_CONTRACT: &str = "ATUNE_BLESS_FACADE_CONTRACT";

/// Whether [`BLESS_FACADE_CONTRACT`] asks this run to rewrite the golden.
///
/// Any value but `1` fails, and so does blessing under CI: a leaked or
/// mistyped variable must not turn a golden gate into a pass that compares
/// nothing.
fn bless_requested() -> bool {
    let Some(value) = env::var_os(BLESS_FACADE_CONTRACT) else {
        return false;
    };
    assert!(
        value == "1",
        "{BLESS_FACADE_CONTRACT} must be unset or 1, not {}",
        value.display()
    );
    assert!(
        env::var_os("CI").is_none(),
        "{BLESS_FACADE_CONTRACT}=1 rewrites a committed golden; CI compares and never blesses"
    );
    true
}
