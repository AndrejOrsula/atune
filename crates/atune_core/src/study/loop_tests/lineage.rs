//! Lineage: fork and restart steps, final-stage estimands and the resource ledger.

use super::support::ForkOnce;
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::objective::{Outcome, TrialCtx};
#[cfg(feature = "system")]
use crate::scheduler::NopScheduler;
use crate::scheduler::{Decision, RestartMode, Scheduler};
use crate::seed;
use crate::seed::Stream;
use crate::seed_protocol::SeedProtocol;
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
use crate::storage::{FinalizedStateRequest, MemStorage, Storage, TrialLifecycleStorage};
use crate::study::{
    Budget, Direction, Evaluation, FinalReport, ForkOrigin, Recipe, ResourceUnit, Restart, Study,
    StudyConfig, StudyView, handle, ledger,
};
#[cfg(feature = "system")]
use crate::test_support::TempDir;
use crate::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState, TrialTemplate};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

/// Restarts the first reporting trial exactly once, with a fixed mutation.
#[derive(Debug)]
struct RestartOnce {
    fired: AtomicBool,
    mode: RestartMode,
}

impl Scheduler for RestartOnce {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if self.fired.swap(true, Ordering::SeqCst) {
            return Ok(Decision::Continue);
        }
        let mut mutation = Assignment::new();
        mutation.insert("x", ParamValue::F64(0.9));
        Ok(Decision::Restart {
            parent: trial.id,
            mutation,
            mode: self.mode,
        })
    }
}

/// What each trial's objective saw: its inherited checkpoint and restart.
type Inherited = Arc<Mutex<BTreeMap<u64, (Option<String>, Option<u64>, Option<Restart>)>>>;

/// Reports two four-step segments from wherever the trial starts, recording a
/// checkpoint at each, and notes what the trial inherited.
fn segment_objective(
    inherited: &Inherited,
) -> impl Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Sync + '_ {
    move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
        inherited.lock().unwrap().insert(
            ctx.meta().number.get(),
            (
                ctx.parent_checkpoint().map(str::to_owned),
                ctx.parent_step(),
                ctx.restart(),
            ),
        );
        let start = ctx.parent_step().unwrap_or(0);
        for step in [start + 4, start + 8] {
            ctx.record_checkpoint(step, format!("ckpt/{}/{step}", ctx.meta().number.get()))?;
            ctx.report(step, &[x])?;
        }
        Ok(x.into())
    }
}

fn x_space() -> SpaceSchema {
    SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap()
}

/// A plain fork writes its `atune.lineage` record with the step of the
/// checkpoint it started from, and the recipe spans parent and child.
#[test]
fn a_fork_records_its_fork_step() {
    let mut mutation = Assignment::new();
    mutation.insert("x", ParamValue::F64(0.9));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        }))
        .budget(Budget::new_with_trials(2))
        .create(
            StudyConfig::new("fork-step")
                .with_seed(5)
                .with_space(x_space()),
        )
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();

    let snapshot = study.snapshot().unwrap();
    let parent = snapshot.view().get(TrialNumber::new(0)).unwrap().id;
    let child = snapshot.view().get(TrialNumber::new(1)).unwrap().id;
    let origin = snapshot.fork_origin(child).copied().unwrap();
    assert_eq!(origin, ForkOrigin::new(parent, Some(8), None));
    assert!(
        snapshot.fork_origin(parent).is_none(),
        "a root has no record"
    );
    assert_eq!(
        inherited.lock().unwrap()[&1],
        (Some("ckpt/0/8".into()), Some(8), None)
    );

    let recipe = study.recipe(child).unwrap();
    let spans: Vec<_> = recipe
        .segments
        .iter()
        .map(|segment| (segment.trial, segment.start_step, segment.end_step))
        .collect();
    assert_eq!(spans, [(0, 0, Some(8)), (1, 8, Some(16))]);
}

/// A fresh restart inherits the donor's configuration and mutation but no
/// checkpoint: no parent link, a donor edge from its record, and a seeded
/// restart the objective can read.
#[test]
fn a_fresh_restart_starts_cold_with_a_seeded_donor_edge() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(RestartOnce {
            fired: AtomicBool::new(false),
            mode: RestartMode::Fresh,
        }))
        .budget(Budget::new_with_trials(2))
        .create(StudyConfig::new("fresh").with_seed(5).with_space(x_space()))
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();

    let snapshot = study.snapshot().unwrap();
    let donor = snapshot.view().get(TrialNumber::new(0)).unwrap();
    let child = snapshot.view().get(TrialNumber::new(1)).unwrap();
    assert_eq!(child.parent, None, "a fresh restart inherits no checkpoint");
    assert_eq!(child.params.get("x"), Some(&ParamValue::F64(0.9)));
    let restart = Restart::new(RestartMode::Fresh, seed::seed_for(5, 1, Stream::Restart));
    assert_eq!(inherited.lock().unwrap()[&1], (None, None, Some(restart)));
    assert_eq!(
        snapshot.fork_origin(child.id).copied(),
        Some(ForkOrigin::new(donor.id, None, Some(restart)))
    );
    let lineage = study.lineage().unwrap();
    assert_eq!(lineage[1].parent, Some(donor.id));
    assert!(lineage[1].is_restart());

    let recipe = study.recipe(child.id).unwrap();
    assert_eq!(
        recipe.segments.len(),
        1,
        "a fresh restart begins its recipe"
    );
    assert_eq!(recipe.segments[0].end_step, Some(8));
}

/// A shrink-and-perturb restart inherits the donor's checkpoint like a fork,
/// and carries its mode and seed.
#[test]
fn a_shrink_perturb_restart_inherits_the_checkpoint() {
    let mode = RestartMode::try_new_with_shrink_perturb(0.4, 0.1).unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(RestartOnce {
            fired: AtomicBool::new(false),
            mode,
        }))
        .budget(Budget::new_with_trials(2))
        .create(
            StudyConfig::new("shrink")
                .with_seed(5)
                .with_space(x_space()),
        )
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();

    let snapshot = study.snapshot().unwrap();
    let donor = snapshot.view().get(TrialNumber::new(0)).unwrap().id;
    let child = snapshot.view().get(TrialNumber::new(1)).unwrap();
    assert_eq!(child.parent, Some(donor));
    let (checkpoint, step, restart) = inherited.lock().unwrap()[&1].clone();
    assert_eq!((checkpoint.as_deref(), step), (Some("ckpt/0/8"), Some(8)));
    assert_eq!(restart.map(|restart| restart.mode), Some(mode));
    assert_eq!(
        snapshot
            .fork_origin(child.id)
            .and_then(|origin| origin.fork_step),
        Some(8)
    );
    let recipe = study.recipe(child.id).unwrap();
    let [_, restart_segment] = recipe.segments.as_slice() else {
        panic!("expected two recipe segments");
    };
    assert_eq!(
        restart_segment
            .event
            .as_ref()
            .map(|event| event.kind.as_str()),
        Some("restart")
    );
}

/// A trial is charged its highest step less the step it forked at, so a fork's
/// inherited prefix is charged once — whatever its state, however many
/// descendants share it, and however far the parent continues.
#[test]
fn the_fidelity_charge_subtracts_each_fork_base() {
    use crate::id::TrialNumber;
    let mut view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
    let mut add = |number: u64, state: TrialState, steps: &[u64]| {
        let mut trial = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(1),
            0,
        );
        trial.state = state;
        trial.intermediates = steps
            .iter()
            .map(|step| Intermediate {
                step: *step,
                values: vec![1.0],
            })
            .collect();
        view.upsert(trial);
    };
    add(0, TrialState::Complete, &[4, 8, 16]); // parent, continued past its fork
    add(1, TrialState::Complete, &[12]); // fork at 8
    add(2, TrialState::Failed, &[10]); // failed fork at 8
    add(3, TrialState::Pruned, &[16]); // second descendant at 8
    add(4, TrialState::Complete, &[8]); // fresh restart, base 0
    add(5, TrialState::Running, &[]); // never reported
    let bases = BTreeMap::from([
        (TrialId::new(2), 8),
        (TrialId::new(3), 8),
        (TrialId::new(4), 8),
    ]);
    let used = handle::fidelity_used(&view, |trial| bases.get(&trial).copied().unwrap_or(0));
    assert_eq!(used, 16 + 4 + 2 + 8 + 8);
    // A base past the highest report saturates rather than wrapping.
    assert_eq!(handle::fidelity_used(&view, |_| 100), 0);
}

/// Through the loop: the fork child's inherited eight steps are not charged
/// again, so the budget admits one more trial than full-step charging would,
/// and a reopened handle reads the bases back from storage.
#[cfg(feature = "system")]
#[test]
fn the_fidelity_budget_charges_a_fork_prefix_once_across_a_reopen() {
    use crate::storage::JournalStorage;

    let dir = TempDir::new("fidelity-budget");
    let path = dir.join("study.atj");
    let builder = |limit: u64, scheduler: Arc<dyn Scheduler>| {
        Study::builder()
            .storage(Arc::new(JournalStorage::try_new(&path).unwrap()) as Arc<dyn Storage>)
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(scheduler)
            .budget(Budget::default().with_fidelity_units(limit))
    };
    let mut mutation = Assignment::new();
    mutation.insert("x", ParamValue::F64(0.9));
    let inherited = Inherited::default();

    // Trial 0 charges 8, its fork 16 - 8, trial 2 another 8: 24 < 25 admits a
    // fourth. Charging the fork's full 16 would stop at three.
    let id = {
        let fork = Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        });
        let study = builder(25, fork)
            .create(
                StudyConfig::new("fidelity-budget")
                    .with_seed(5)
                    .with_space(x_space()),
            )
            .unwrap();
        study.optimize(segment_objective(&inherited)).unwrap();
        assert_eq!(study.trial_count().unwrap(), 4);
        study.id()
    };

    // 32 used; a limit of 33 admits exactly one more only if the reopened
    // handle still subtracts the fork's base. No scheduler forks this time:
    // a fork child is an already-reserved replacement, which the fidelity limit
    // does not hold back.
    let study = builder(33, Arc::new(NopScheduler)).load(id).unwrap();
    study.optimize(segment_objective(&inherited)).unwrap();
    assert_eq!(study.trial_count().unwrap(), 5);
    drop(study);
}

// ------------------------------------------------- final-stage estimands

/// What one final-stage replay saw: its trial number, estimand, inherited
/// checkpoint and step, recipe, and the configuration `suggest` returned.
#[derive(Debug, Clone, PartialEq)]
struct Replayed {
    number: u64,
    evaluation: Option<Evaluation>,
    checkpoint: Option<String>,
    step: Option<u64>,
    recipe: Option<Recipe>,
    x: f64,
}

type Replays = Arc<Mutex<Vec<Replayed>>>;

/// A replay objective that notes what it saw, then trains a little like
/// [`segment_objective`] — reporting and checkpointing — so a test can prove
/// none of it reaches the finished trial. Scores `x + 0.5`.
fn replay_objective(
    replays: &Replays,
) -> impl Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Sync + '_ {
    move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
        replays.lock().unwrap().push(Replayed {
            number: ctx.meta().number.get(),
            evaluation: ctx.evaluation(),
            checkpoint: ctx.parent_checkpoint().map(str::to_owned),
            step: ctx.parent_step(),
            recipe: ctx.recipe().cloned(),
            x,
        });
        let start = ctx.parent_step().unwrap_or(0);
        ctx.record_checkpoint(start + 100, "replay/ckpt")?;
        ctx.report(start + 100, &[x])?;
        Ok((x + 0.5).into())
    }
}

/// Two test seeds and the `x` space.
fn estimand_config(name: &str) -> StudyConfig {
    StudyConfig::new(name)
        .with_seed(5)
        .with_space(x_space())
        .with_seed_protocol(SeedProtocol::new().with_test_seeds(2))
}

/// A study whose trial 0 forks trial 1 at step 8 (x = 0.9), both trained by
/// [`segment_objective`], on `storage`.
fn forked_estimand_study(storage: Arc<dyn Storage>, name: &str) -> Study {
    let mut mutation = Assignment::new();
    mutation.insert("x", ParamValue::F64(0.9));
    let study = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        }))
        .budget(Budget::new_with_trials(2))
        .create(estimand_config(name))
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();
    study
}

fn by_id(view: &StudyView, id: TrialId) -> Option<&FrozenTrial> {
    view.all().find(|trial| trial.id == id)
}

fn trial_id(study: &Study, number: u64) -> TrialId {
    study
        .snapshot()
        .unwrap()
        .view()
        .get(TrialNumber::new(number))
        .unwrap()
        .id
}

/// The checkpoint estimand hands every test replicate the trial's latest
/// checkpoint and step under `Evaluation::Checkpoint`, with the recorded
/// configuration; nothing the replay reports or checkpoints reaches the
/// finished trial; its replicates land in the `atune.estimate` record, not
/// the fan; and a trial that never checkpointed is ineligible without running.
#[test]
fn the_checkpoint_estimand_evaluates_the_latest_checkpoint_without_training() {
    use crate::study::{EstimateSource, Evaluation};

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .create(estimand_config("checkpoint-estimand"))
        .unwrap();
    // Trial 0 checkpoints at 4 and 8; trial 1 never checkpoints.
    let inherited = Inherited::default();
    let train = segment_objective(&inherited);
    study
        .optimize(|ctx: &mut TrialCtx<'_>| {
            if ctx.meta().number.get() == 0 {
                return train(ctx);
            }
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            ctx.report(4, &[x])?;
            Ok(x.into())
        })
        .unwrap();
    let (first, second) = (trial_id(&study, 0), trial_id(&study, 1));
    let before = study.snapshot().unwrap();
    let checkpoints_before = study.trial_checkpoints(first).unwrap();

    let replays = Replays::default();
    let report = study
        .evaluate_checkpoints(replay_objective(&replays), 2)
        .unwrap();
    assert_eq!(report.entries.len(), 2);
    let entry = |number: u64| {
        report
            .entries
            .iter()
            .find(|entry| entry.number.get() == number)
            .unwrap()
    };
    let x0 = before
        .view()
        .get(TrialNumber::new(0))
        .unwrap()
        .params
        .get("x")
        .copied();
    let Some(ParamValue::F64(x0)) = x0 else {
        panic!("trial 0 recorded x")
    };
    assert_eq!(entry(0).test_value, x0 + 0.5);
    assert!(
        entry(1).test_value.is_nan(),
        "a trial without a checkpoint is ineligible"
    );
    assert_eq!(report.best.map(TrialNumber::get), Some(0));

    let seen = replays.lock().unwrap().clone();
    assert_eq!(seen.len(), 2, "two test seeds, and none for trial 1");
    for replay in &seen {
        assert_eq!(
            replay,
            &Replayed {
                number: 0,
                evaluation: Some(Evaluation::Checkpoint),
                checkpoint: Some("ckpt/0/8".into()),
                step: Some(8),
                recipe: None,
                x: x0,
            }
        );
    }

    let after = study.snapshot().unwrap();
    for id in [first, second] {
        let (old, new) = (by_id(before.view(), id), by_id(after.view(), id));
        assert_eq!(old, new, "the finished trial is untouched");
    }
    assert_eq!(study.trial_checkpoints(first).unwrap(), checkpoints_before);
    assert!(
        after.trial_fan(first).is_none(),
        "the fan's test set is untouched"
    );
    let record = after
        .estimate(first)
        .and_then(|estimates| estimates.get(Evaluation::Checkpoint))
        .unwrap();
    assert_eq!(
        record.source,
        EstimateSource::Checkpoint {
            step: 8,
            reference: "ckpt/0/8".into()
        }
    );
    let [first_replicate, _] = record.replicates.as_slice() else {
        panic!("expected two replicates");
    };
    assert!(
        first_replicate
            .intermediates
            .iter()
            .any(|report| report.step == 108),
        "the replay's reports are captured on its replicate"
    );
    assert!(after.estimate(first).unwrap().recipe.is_none());
    assert!(
        after.estimate(second).is_none(),
        "nothing is stored for trial 1"
    );
}

/// A stored checkpoint estimate is reused for the same checkpoint and rerun,
/// overwriting only that estimand's record, when it evaluated another.
#[test]
fn a_checkpoint_estimate_is_reused_only_for_the_same_checkpoint() {
    use crate::study::estimate::{ESTIMATE_STATE, EstimateRecord, TrialEstimates};
    use crate::study::{EstimateSource, Evaluation};

    let mem = Arc::new(MemStorage::new());
    let study = forked_estimand_study(Arc::clone(&mem) as Arc<dyn Storage>, "reuse");
    let replays = Replays::default();
    let first = study
        .evaluate_checkpoints(replay_objective(&replays), 1)
        .unwrap();
    let ran = replays.lock().unwrap().len();
    assert_eq!(ran, 2);
    let again = study
        .evaluate_checkpoints(replay_objective(&replays), 1)
        .unwrap();
    assert_eq!(
        replays.lock().unwrap().len(),
        ran,
        "a complete set is reused"
    );
    assert_eq!(first, again);
    let ranked = first.entries[0].trial;

    // Pretend the stored set evaluated an older checkpoint, beside a recipe
    // record that must survive the rerun.
    let stored = study.snapshot().unwrap().estimate(ranked).cloned().unwrap();
    let mut stale = TrialEstimates::default();
    let replicates = stored.checkpoint.unwrap().replicates;
    stale.set(
        Evaluation::Checkpoint,
        EstimateRecord::new(
            EstimateSource::Checkpoint {
                step: 4,
                reference: "old".into(),
            },
            replicates.clone(),
        ),
    );
    stale.set(
        Evaluation::Recipe,
        EstimateRecord::new(EstimateSource::Recipe { json: "{}".into() }, replicates),
    );
    let (scope, blob) = ESTIMATE_STATE
        .prepare_write(mem.as_ref(), study.id(), ranked, &stale)
        .unwrap();
    TrialLifecycleStorage::put_finalized_state(
        mem.as_ref(),
        FinalizedStateRequest::new(ranked, scope, blob),
    )
    .unwrap();

    study
        .evaluate_checkpoints(replay_objective(&replays), 1)
        .unwrap();
    assert_eq!(
        replays.lock().unwrap().len(),
        ran + 2,
        "another checkpoint reruns"
    );
    let estimates = study.snapshot().unwrap().estimate(ranked).cloned().unwrap();
    assert!(matches!(
        estimates.checkpoint.unwrap().source,
        EstimateSource::Checkpoint { step, .. } if step != 4
    ));
    assert_eq!(
        estimates.recipe.unwrap().source,
        EstimateSource::Recipe { json: "{}".into() },
        "only the rerun estimand's record is replaced"
    );
}

/// The recipe estimand hands the replay the trial's recipe and its first
/// segment's configuration, with no checkpoint; a reevaluate replay sees no
/// estimand; the stored source is the recipe's exact compact JSON.
#[test]
fn the_recipe_estimand_replays_the_schedule_from_its_first_configuration() {
    use crate::study::{EstimateSource, Evaluation};

    let study = forked_estimand_study(Arc::new(MemStorage::new()), "recipe-estimand");
    let (root, child) = (trial_id(&study, 0), trial_id(&study, 1));
    let snapshot = study.snapshot().unwrap();
    let Some(&ParamValue::F64(root_x)) = by_id(snapshot.view(), root).unwrap().params.get("x")
    else {
        panic!("the root recorded x")
    };

    let replays = Replays::default();
    let report = study.replay_recipes(replay_objective(&replays), 2).unwrap();
    assert_eq!(report.entries.len(), 2);
    let seen = replays.lock().unwrap().clone();
    assert_eq!(seen.len(), 4);
    let recipe = study.recipe(child).unwrap();
    assert_eq!(recipe.segments.len(), 2);
    let first_trial_replays = seen.iter().filter(|replay| replay.number == 1);
    for replay in first_trial_replays {
        assert_eq!(replay.evaluation, Some(Evaluation::Recipe));
        assert_eq!(replay.recipe.as_ref(), Some(&recipe));
        assert_eq!((replay.checkpoint.as_ref(), replay.step), (None, None));
        assert_eq!(
            replay.x, root_x,
            "suggest returns the first segment's configuration, not the leaf's 0.9"
        );
    }
    let child_entry = report
        .entries
        .iter()
        .find(|entry| entry.trial == child)
        .unwrap();
    assert_eq!(child_entry.test_value, root_x + 0.5);

    let record = study
        .snapshot()
        .unwrap()
        .estimate(child)
        .and_then(|estimates| estimates.recipe.clone())
        .unwrap();
    assert_eq!(
        record.source,
        EstimateSource::Recipe {
            json: recipe.to_compact_json().unwrap()
        }
    );
    study.replay_recipes(replay_objective(&replays), 2).unwrap();
    assert_eq!(
        replays.lock().unwrap().len(),
        4,
        "the same recipe is reused"
    );

    // Configuration re-evaluation is not an estimand.
    replays.lock().unwrap().clear();
    study.reevaluate(replay_objective(&replays), 1).unwrap();
    assert!(
        replays
            .lock()
            .unwrap()
            .iter()
            .all(|replay| replay.evaluation.is_none() && replay.recipe.is_none())
    );
}

/// A legacy fork (a parent link without an `atune.lineage` record) has no
/// recipe, so the whole call fails before any objective runs.
#[test]
fn the_recipe_estimand_refuses_a_legacy_fork() {
    let mem = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::clone(&mem) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(estimand_config("legacy"))
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();
    let root = trial_id(&study, 0);
    // Written the way a pre-lineage writer did: a raw fork, completed.
    let legacy = mem
        .create_trial(
            study.id(),
            Some(TrialTemplate::new_with_parent_and_mutation(
                root,
                Assignment::new(),
            )),
        )
        .unwrap()
        .id;
    assert!(
        mem.try_transition(legacy, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    mem.set_values(legacy, &[0.0]).unwrap();
    assert!(
        mem.try_transition(legacy, TrialState::Running, TrialState::Complete)
            .unwrap()
    );

    let replays = Replays::default();
    let error = study
        .replay_recipes(replay_objective(&replays), 2)
        .unwrap_err();
    assert!(
        matches!(error, Error::Lineage { trial: 1, .. }),
        "{error:?}"
    );
    assert!(replays.lock().unwrap().is_empty(), "nothing ran");
    assert!(study.snapshot().unwrap().estimate(root).is_none());
}

/// Both estimands' records survive a journal reopen and are reused by the
/// reopened handle.
#[cfg(feature = "system")]
#[test]
fn estimates_persist_across_a_journal_reopen() {
    use crate::storage::JournalStorage;
    use crate::study::Evaluation;

    let dir = TempDir::new("estimate-reopen");
    let path = dir.join("study.atj");
    let open = || Arc::new(JournalStorage::try_new(&path).unwrap()) as Arc<dyn Storage>;
    let replays = Replays::default();
    let (id, child, reports) = {
        let study = forked_estimand_study(open(), "estimate-reopen");
        let checkpoint = study
            .evaluate_checkpoints(replay_objective(&replays), 2)
            .unwrap();
        let recipe = study.replay_recipes(replay_objective(&replays), 2).unwrap();
        (study.id(), trial_id(&study, 1), (checkpoint, recipe))
    };
    let ran = replays.lock().unwrap().len();
    assert_eq!(ran, 8);

    let study = Study::builder()
        .storage(open())
        .clock(Arc::new(ManualClock::new(0)))
        .load(id)
        .unwrap();
    let estimates = study.snapshot().unwrap().estimate(child).cloned().unwrap();
    assert_eq!(
        estimates
            .records()
            .map(|(evaluation, record)| (evaluation, record.replicates.len()))
            .collect::<Vec<_>>(),
        [(Evaluation::Checkpoint, 2), (Evaluation::Recipe, 2)]
    );
    let checkpoint = study
        .evaluate_checkpoints(replay_objective(&replays), 2)
        .unwrap();
    let recipe = study.replay_recipes(replay_objective(&replays), 2).unwrap();
    assert_eq!(
        replays.lock().unwrap().len(),
        ran,
        "the reopened handle reuses both"
    );
    assert_eq!((checkpoint, recipe), reports);
    drop(study);
}

/// Overlapping estimands keep each other's records: both calls snapshot
/// before either writes, the checkpoint call finishes first, and the recipe
/// call's later write still carries the checkpoint record.
#[test]
fn overlapping_estimands_keep_each_others_records() {
    use crate::study::Evaluation;
    use std::sync::Barrier;

    let study = forked_estimand_study(Arc::new(MemStorage::new()), "overlap");
    let child = trial_id(&study, 1);
    let replays = Replays::default();
    let replay = replay_objective(&replays);
    let (started, checkpointed) = (Barrier::new(2), Barrier::new(2));
    let (first_checkpoint, first_recipe) = (AtomicBool::new(false), AtomicBool::new(false));
    thread::scope(|scope| {
        scope.spawn(|| {
            study
                .evaluate_checkpoints(
                    |ctx: &mut TrialCtx<'_>| {
                        if !first_checkpoint.swap(true, Ordering::SeqCst) {
                            started.wait();
                        }
                        replay(ctx)
                    },
                    2,
                )
                .unwrap();
            checkpointed.wait();
        });
        study
            .replay_recipes(
                |ctx: &mut TrialCtx<'_>| {
                    if !first_recipe.swap(true, Ordering::SeqCst) {
                        started.wait();
                        checkpointed.wait();
                    }
                    replay(ctx)
                },
                2,
            )
            .unwrap();
    });
    let estimates = study.snapshot().unwrap().estimate(child).cloned().unwrap();
    assert_eq!(
        estimates
            .records()
            .map(|(evaluation, _)| evaluation)
            .collect::<Vec<_>>(),
        [Evaluation::Checkpoint, Evaluation::Recipe]
    );
}

// ------------------------------------------------------ resource ledger

/// Through the loop: a fork child is charged only what it trained, ages
/// along its donor's chain, and lists each evaluation stage; a
/// shrink-and-perturb child's age restarts at its fork step; the total is the
/// fidelity charge.
#[test]
fn the_resource_ledger_reports_charge_lineage_age_and_evaluations() {
    use crate::study::{Evaluation, EvaluationStage};

    let study = forked_estimand_study(Arc::new(MemStorage::new()), "ledger");
    let replays = Replays::default();
    study.reevaluate(replay_objective(&replays), 2).unwrap();
    study
        .evaluate_checkpoints(replay_objective(&replays), 2)
        .unwrap();
    let replayed = report_number(&study.replay_recipes(replay_objective(&replays), 1).unwrap());
    let snapshot = study.snapshot().unwrap();
    let ledger = study.resource_ledger().unwrap();
    assert_eq!(ledger, snapshot.resource_ledger());
    assert_eq!(ledger.unit, ResourceUnit::Steps);
    let rows: Vec<_> = ledger
        .trials
        .iter()
        .map(|entry| (entry.number.get(), entry.trained, entry.lineage, entry.age))
        .collect();
    assert_eq!(rows, [(0, 8, 8, 8), (1, 8, 16, 16)]);
    assert_eq!(
        ledger.total,
        handle::fidelity_used(snapshot.view(), |trial| {
            ledger::charge_base(snapshot.fork_origin(trial))
        })
    );
    assert_eq!(
        ledger.total, 16,
        "the inherited eight steps are charged once"
    );
    let stages = |number: usize| -> Vec<_> {
        ledger.trials[number]
            .evaluations
            .iter()
            .map(|evaluation| (evaluation.stage, evaluation.replicates))
            .collect()
    };
    let both = [
        (EvaluationStage::Configuration, 2),
        (EvaluationStage::Estimate(Evaluation::Checkpoint), 2),
    ];
    for number in [0_usize, 1] {
        let mut want = both.to_vec();
        if number as u64 == replayed {
            want.push((EvaluationStage::Estimate(Evaluation::Recipe), 2));
        }
        assert_eq!(stages(number), want, "trial {number}");
    }

    let mode = RestartMode::try_new_with_shrink_perturb(0.5, 0.1).unwrap();
    let restarted = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(RestartOnce {
            fired: AtomicBool::new(false),
            mode,
        }))
        .budget(Budget::new_with_trials(2))
        .create(estimand_config("ledger-restart"))
        .unwrap();
    let inherited = Inherited::default();
    restarted.optimize(segment_objective(&inherited)).unwrap();
    let ledger = restarted.resource_ledger().unwrap();
    let rows: Vec<_> = ledger
        .trials
        .iter()
        .map(|entry| (entry.trained, entry.lineage, entry.age))
        .collect();
    assert_eq!(rows, [(8, 8, 8), (8, 16, 8)], "the restart resets the age");
    assert!(
        ledger
            .trials
            .iter()
            .all(|entry| entry.evaluations.is_empty())
    );
}

/// The number of the single entry of a one-candidate report.
fn report_number(report: &FinalReport) -> u64 {
    let [entry] = report.entries.as_slice() else {
        panic!("expected one report entry");
    };
    entry.number.get()
}
