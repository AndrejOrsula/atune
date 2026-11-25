//! The `Pbt` and `Pb2` schedulers: forks, recipes, estimands and validation.

use pyo3::prelude::{PyAnyMethods, Python};
use std::collections::{BTreeMap, HashSet};

use super::support;

/// 19. A PBT study materializes fork children and `lineage()` shows them: at
///     least one node reports `is_fork == True` with a parent.
///
/// This could not pass before the delegation: the hand-rolled loop dropped the
/// scheduler's `Decision::Fork` requests entirely, so `lineage()` never showed a
/// fork node.
#[test]
fn pbt_forks_appear_in_lineage() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"pbt_forks",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           scheduler=atune.schedulers.Pbt(1), seed=7)
count = {"n": 0}
def objective(trial):
    trial.suggest_float("lr", 1e-3, 1.0, log=True)
    trial.record_checkpoint(1, "ckpt")  # a fork child resumes from this
    n = count["n"]
    count["n"] += 1
    # A spread of values each interval gives PBT clear top and bottom performers.
    value = float(n % 5)
    trial.report(value, 1)
    return value
study.optimize(objective, n_trials=20)
nodes = study.lineage()
n_forks = sum(1 for node in nodes if node.is_fork)
n_with_parent = sum(1 for node in nodes if node.parent is not None)
n_trials = len(study.trials)
"#,
        );
        let n_forks: usize = module.getattr("n_forks").unwrap().extract().unwrap();
        let n_with_parent: usize = module.getattr("n_with_parent").unwrap().extract().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(
            n_trials, 20,
            "the budget bounds total trials (roots + forks)"
        );
        assert!(
            n_forks >= 1,
            "a PBT study must materialize at least one fork child (got {n_forks})"
        );
        assert!(
            n_with_parent >= 1,
            "a fork node must record its parent (got {n_with_parent})"
        );
    });
}

/// 19b. Fork nodes carry their fork step, and `Study.recipe` returns the
///      versioned schedule of a fork leaf as a dict.
#[test]
fn pbt_fork_recipes_are_exported() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"pbt_recipe",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           scheduler=atune.schedulers.Pbt(1), seed=7)
count = {"n": 0}
def objective(trial):
    trial.suggest_float("lr", 1e-3, 1.0, log=True)
    trial.record_checkpoint(1, "ckpt")
    n = count["n"]
    count["n"] += 1
    value = float(n % 5)
    trial.report(value, 1)
    return value
study.optimize(objective, n_trials=20)
fork = next(node for node in study.lineage() if node.is_fork)
fork_shape = (fork.fork_step, fork.is_restart, fork.restart)
recipe = study.recipe(fork.number)
header = (recipe["schema"], recipe["version"], recipe["leaf"])
last = recipe["segments"][-1]
last_event = (last["trial"], last["start_step"], last["event"]["kind"])
try:
    study.recipe(999)
    missing = None
except atune.AtuneError as error:
    missing = str(error)
"#,
        );
        let fork_shape: (Option<u64>, bool, Option<String>) =
            module.getattr("fork_shape").unwrap().extract().unwrap();
        assert_eq!(fork_shape, (Some(1), false, None));
        let fork_number: u64 = module
            .getattr("fork")
            .unwrap()
            .getattr("number")
            .unwrap()
            .extract()
            .unwrap();
        let header: (String, u32, u64) = module.getattr("header").unwrap().extract().unwrap();
        assert_eq!(header, ("atune.recipe".to_owned(), 1, fork_number));
        let last_event: (u64, u64, String) =
            module.getattr("last_event").unwrap().extract().unwrap();
        assert_eq!(last_event, (fork_number, 1, "fork".to_owned()));
        let missing: Option<String> = module.getattr("missing").unwrap().extract().unwrap();
        assert!(
            missing.is_some_and(|message| message.contains("999")),
            "an unknown trial number raises AtuneError"
        );
    });
}

/// 19c. The two PBT estimands rank the same top trials as `reevaluate`: the
///      checkpoint estimand hands the objective each trial's latest checkpoint
///      with `evaluation == "checkpoint"`, the recipe estimand hands it the
///      parsed recipe with `evaluation == "recipe"`, and the resource ledger
///      counts every stored stage's replicates.
#[test]
fn pbt_estimands_and_the_resource_ledger_are_exported() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"pbt_estimands",
            cr#"
import atune
study = atune.create_study(direction="minimize", n_test_seeds=2,
                           scheduler=atune.schedulers.Pbt(1), seed=7)
count = {"n": 0}
seen = []
def objective(trial):
    lr = trial.suggest_float("lr", 1e-3, 1.0, log=True)
    if trial.evaluation is not None:
        recipe = trial.recipe
        seen.append((trial.evaluation, trial.parent_checkpoint,
                     None if recipe is None else recipe["schema"]))
        return lr
    trial.record_checkpoint(1, "ckpt")
    n = count["n"]
    count["n"] += 1
    value = float(n % 5)
    trial.report(value, 1)
    return value
study.optimize(objective, n_trials=20)
checkpoints = study.evaluate_checkpoints(objective, top_k=2)
checkpoint_seen = list(seen)
seen.clear()
recipes = study.replay_recipes(objective, top_k=2)
recipe_seen = list(seen)
seen.clear()
reused = study.replay_recipes(objective, top_k=2)
n_reused_calls = len(seen)
shapes = [(type(report).__name__, len(report.entries))
          for report in (checkpoints, recipes, reused)]
same_ranking = ([entry.number for entry in checkpoints.entries]
                == [entry.number for entry in recipes.entries])
ledger = study.resource_ledger()
top = checkpoints.entries[0].number
top_entry = next(entry for entry in ledger.trials if entry.number == top)
ledger_shape = (ledger.unit, len(ledger.trials),
                ledger.total == sum(entry.trained for entry in ledger.trials))
top_evaluations = top_entry.evaluations
top_amounts = (top_entry.trained, top_entry.lineage, top_entry.age,
               top_entry.state == atune.TrialState.COMPLETE)
"#,
        );
        let shapes: Vec<(String, usize)> = module.getattr("shapes").unwrap().extract().unwrap();
        assert_eq!(shapes, vec![("ReevalReport".to_owned(), 2); 3]);
        let same_ranking: bool = module.getattr("same_ranking").unwrap().extract().unwrap();
        assert!(
            same_ranking,
            "both estimands rank the same tune-ranked trials"
        );
        let checkpoint_seen: Vec<(String, Option<String>, Option<String>)> = module
            .getattr("checkpoint_seen")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(
            checkpoint_seen,
            vec![("checkpoint".to_owned(), Some("ckpt".to_owned()), None); 4],
            "top_k * n_test_seeds checkpoint evaluations, each without a recipe"
        );
        let recipe_seen: Vec<(String, Option<String>, Option<String>)> =
            module.getattr("recipe_seen").unwrap().extract().unwrap();
        assert_eq!(
            recipe_seen,
            vec![("recipe".to_owned(), None, Some("atune.recipe".to_owned())); 4],
            "a recipe replay trains afresh from the parsed recipe"
        );
        let n_reused_calls: usize = module.getattr("n_reused_calls").unwrap().extract().unwrap();
        assert_eq!(n_reused_calls, 0, "a stored estimate is reused");

        let ledger_shape: (String, usize, bool) =
            module.getattr("ledger_shape").unwrap().extract().unwrap();
        assert_eq!(ledger_shape, ("steps".to_owned(), 20, true));
        let top_evaluations: BTreeMap<String, usize> = module
            .getattr("top_evaluations")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(
            top_evaluations,
            BTreeMap::from([("checkpoint".to_owned(), 2), ("recipe".to_owned(), 2)])
        );
        let top_amounts: (u64, u64, u64, bool) =
            module.getattr("top_amounts").unwrap().extract().unwrap();
        assert_eq!(top_amounts.1, 1, "every trial's recipe ends at step 1");
        assert!(top_amounts.0 <= top_amounts.1 && top_amounts.2 <= top_amounts.1);
        assert!(top_amounts.3);
    });
}

/// 19d. `Pbt(restart=...)` turns exploits into restarts the child reads from
///      `Trial.restart`, and every misuse of its keywords raises naming the
///      keyword.
#[test]
fn pbt_restarts_are_configurable_and_validated() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"pbt_restart",
            cr#"
import atune
def run(**restart):
    study = atune.create_study(direction="minimize", seed=7,
                               scheduler=atune.schedulers.Pbt(1, **restart))
    count = {"n": 0}
    restarts = []
    def objective(trial):
        trial.suggest_float("lr", 1e-3, 1.0, log=True)
        if trial.restart is not None:
            restarts.append((trial.restart, trial.parent_checkpoint))
        trial.record_checkpoint(1, "ckpt")
        n = count["n"]
        count["n"] += 1
        value = float(n % 5)
        trial.report(value, 1)
        return value
    study.optimize(objective, n_trials=20)
    flags = [node.restart for node in study.lineage() if node.is_restart]
    return restarts, flags
plain, plain_flags = run()
fresh, fresh_flags = run(restart="fresh")
shrunk, shrunk_flags = run(restart="shrink_perturb", shrink=0.5, noise=0.01)
n_plain = len(plain)
fresh_keys = sorted(fresh[0][0])
fresh_shape = (fresh[0][0]["mode"], fresh[0][1], set(fresh_flags))
shrunk_shape = (shrunk[0][0]["mode"], shrunk[0][0]["shrink"],
                shrunk[0][0]["noise"], shrunk[0][1], set(shrunk_flags))
errors = []
for keywords in (dict(restart="shrink_perturb"),
                 dict(restart="shrink_perturb", shrink=0.0, noise=0.1),
                 dict(restart="shrink_perturb", shrink=0.5, noise=-1.0),
                 dict(restart="bogus"),
                 dict(shrink=0.5),
                 dict(restart="fresh", noise=0.1)):
    try:
        atune.schedulers.Pbt(1, **keywords)
        errors.append(None)
    except atune.AtuneError as error:
        errors.append(str(error))
"#,
        );
        let n_plain: usize = module.getattr("n_plain").unwrap().extract().unwrap();
        assert_eq!(n_plain, 0, "the default still forks");
        let fresh_keys: Vec<String> = module.getattr("fresh_keys").unwrap().extract().unwrap();
        assert_eq!(fresh_keys, ["mode", "seed"]);
        let fresh_shape: (String, Option<String>, HashSet<Option<String>>) =
            module.getattr("fresh_shape").unwrap().extract().unwrap();
        assert_eq!(
            fresh_shape,
            (
                "fresh".to_owned(),
                None,
                HashSet::from([Some("fresh".to_owned())])
            )
        );
        let shrunk_shape: (String, f64, f64, Option<String>, HashSet<Option<String>>) =
            module.getattr("shrunk_shape").unwrap().extract().unwrap();
        assert_eq!(
            shrunk_shape,
            (
                "shrink_perturb".to_owned(),
                0.5,
                0.01,
                Some("ckpt".to_owned()),
                HashSet::from([Some("shrink_perturb".to_owned())])
            )
        );
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        let expected = [
            "needs both shrink= and noise=",
            "shrink= must be in (0, 1], got 0",
            "noise= must be finite and non-negative, got -1",
            "restart= must be None",
            "shrink= applies only to restart=\"shrink_perturb\"",
            "noise= applies only to restart=\"shrink_perturb\"",
        ];
        for (error, expected) in errors.iter().zip(expected) {
            assert!(
                error
                    .as_deref()
                    .is_some_and(|message| message.contains(expected)),
                "expected an error containing {expected:?}, got {error:?}"
            );
        }
        assert_eq!(errors.len(), expected.len());
    });
}

/// `atune.schedulers.Pb2` drives a study's exploits with and without the opt-in
/// settings, replays a fixed seed, and raises on invalid keywords naming them.
#[test]
fn pb2_scheduler_forks_replays_and_validates() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"pb2_scheduler",
            cr#"
import atune
def run(**keywords):
    study = atune.create_study(direction="minimize", seed=11,
                               scheduler=atune.schedulers.Pb2(1, **keywords))
    count = {"n": 0}
    def objective(trial):
        lr = trial.suggest_float("lr", 1e-3, 1.0, log=True)
        trial.suggest_float("gamma", 0.9, 0.999)
        trial.record_checkpoint(1, "ckpt")
        n = count["n"]
        count["n"] += 1
        value = float(n % 6) + lr
        trial.report(value, 1)
        return value
    study.optimize(objective, n_trials=24)
    forks = sum(1 for node in study.lineage() if node.is_fork)
    return forks, [sorted(t.params.items()) for t in study.trials]
fixes = dict(estimated_noise=True, round_time=True, segments=True,
             start_fitness=True, sibling_diversity=True, trust_region=0.2)
plain_forks, plain_params = run()
fixed_forks, fixed_params = run(**fixes)
replayed = run(**fixes)[1] == fixed_params
errors = []
for keywords in (dict(start_fitness=True),
                 dict(trust_region=0.0),
                 dict(trust_region=1.5),
                 dict(candidates=0),
                 dict(beta=-1.0),
                 dict(tie_break="bogus"),
                 dict(horizon=0),
                 dict(restart="shrink_perturb")):
    try:
        atune.schedulers.Pb2(1, **keywords)
        errors.append(None)
    except atune.AtuneError as error:
        errors.append(str(error))
"#,
        );
        let plain_forks: usize = module.getattr("plain_forks").unwrap().extract().unwrap();
        let fixed_forks: usize = module.getattr("fixed_forks").unwrap().extract().unwrap();
        assert!(plain_forks > 0, "the default PB2 exploits");
        assert!(
            fixed_forks > 0,
            "PB2 with every configured setting exploits"
        );
        let replayed: bool = module.getattr("replayed").unwrap().extract().unwrap();
        assert!(replayed, "a fixed seed replays the same trials");
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        let named = [
            "segments=True",
            "trust_region=",
            "trust_region=",
            "candidates=",
            "beta=",
            "tie_break",
            "horizon",
            "shrink=",
        ];
        for (error, keyword) in errors.iter().zip(named) {
            let message = error.as_deref().unwrap_or("accepted");
            assert!(message.contains(keyword), "{keyword}: got {message:?}");
        }
    });
}

/// `Pbt` accepts a horizon and a tie policy and rejects invalid values.
#[test]
fn pbt_accepts_a_horizon_and_a_tie_policy() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"pbt_knobs",
            cr#"
import atune
atune.schedulers.Pbt(10, horizon=100, tie_break="seeded")
errors = []
for kwargs in ({"horizon": 0}, {"tie_break": "random"}):
    try:
        atune.schedulers.Pbt(10, **kwargs)
        errors.append("accepted")
    except atune.AtuneError as error:
        errors.append(str(error))
"#,
        );
        let errors: Vec<String> = module.getattr("errors").unwrap().extract().unwrap();
        assert!(errors[0].contains("horizon"), "{errors:?}");
        assert!(errors[1].contains("tie_break"), "{errors:?}");
    });
}

/// `shrink=1.0` and `noise=0.0` are the inclusive edges of the shrink-perturb
/// restart settings (shrink in (0, 1], noise finite and non-negative), so the
/// scheduler accepts them instead of raising.
#[test]
fn pbt_shrink_perturb_accepts_its_boundary_settings() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"pbt_restart_boundary",
            cr#"
import atune
scheduler = atune.schedulers.Pbt(1, restart="shrink_perturb", shrink=1.0, noise=0.0)
kind = type(scheduler).__name__
"#,
        );
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        assert_eq!(kind, "Scheduler");
    });
}
