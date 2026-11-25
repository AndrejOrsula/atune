//! Fidelity tests for `atune import` and `atune::optuna_compat::import_journal`.
//!
//! Three layers, from exact fixtures to a live Optuna cross-check:
//!
//! - **Committed-fixture import** (always runs; new pins need Python stdlib): replay the Optuna
//!   4.9.0 journals under `tests/fixtures/` — the granular `optimize` form, the
//!   multi-objective form, and the `add_trial` template form (which also carries
//!   a non-finite `Infinity` value) — into a `MemStorage` and assert the exact
//!   study name, directions, trial count, params (categorical by label/index),
//!   values and intermediate curve.
//! - **Self round-trip** (always runs): build an atune study, `export_study` it
//!   to an in-memory Optuna journal, `import_journal` it back into a fresh
//!   storage, and assert the reconstruction matches — including a pruned trial,
//!   an intermediate curve, a categorical, a bool, and non-finite (`+inf`, `NaN`,
//!   `-inf`) objective values.
//! - **Real-Optuna round-trip** (explicit ignored gate, pinned Optuna 5.1.0):
//!   generate a journal with `optuna.optimize`, import and spot-check its trials.
//!   Missing/wrong Optuna fails when invoked through `ATUNE_OPTUNA_PYTHON`.

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::panic,
    clippy::unreadable_literal,
    reason = "shared interop helpers assert directly against fixture values copied verbatim \
              from Optuna's own output, whose exact digits are the point"
)]

mod interop_support;

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use atune::id::{StudyId, TrialId};
use atune::optuna_compat;
use atune::optuna_compat::ImportReport;
use atune::seed_protocol::{Aggregate, SeedProtocol};
use atune::space::{CatChoiceValue, CatChoices, Distribution, ParamValue, Scale};
use atune::storage::{MemStorage, Storage};
use atune::study::{Direction, ResourceUnit, Study, StudyConfig, StudyReader};
use atune::trial::{FrozenTrial, TrialState};
use std::fs;

const STUDY: StudyId = StudyId::new(0);

/// The path to a committed fixture journal.
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Imports a fixture journal into a fresh `MemStorage`.
fn import_fixture(name: &str) -> (Arc<dyn Storage>, ImportReport) {
    let text = fs::read_to_string(fixture(name)).unwrap();
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let report = optuna_compat::import_journal(Cursor::new(text.into_bytes()), storage.as_ref())
        .expect("fixture imports cleanly");
    (storage, report)
}

/// `true` if two objective values are equal, treating `NaN` as equal to `NaN`.
fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b
}

// --------------------------------------------------------------- fixture import

#[test]
fn granular_optimize_fixture_imports_exactly() {
    // Optuna's `optimize` form: empty CREATE_TRIAL + a trial_id-keyed stream.
    let (storage, report) = import_fixture("optuna_single_v1.journal");
    assert_eq!(report.studies, 1);
    assert_eq!(report.trials, 3);

    let config = storage.study_config(STUDY).unwrap();
    assert_eq!(config.name(), "single_min");
    assert_eq!(config.directions(), [Direction::Minimize]);

    // #0 complete: a categorical resolved by index to its label, the recorded
    // objective, and the whole five-point intermediate curve.
    let t0 = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(t0.state, TrialState::Complete);
    assert_eq!(t0.single_objective_value(), Some(0.4204070212403644));
    assert_eq!(t0.params.get("opt"), Some(&ParamValue::Cat(2)));
    match t0.distributions.get("opt") {
        Some(Distribution::Cat { choices }) => assert_eq!(choices.label(2), Some("rmsprop")),
        other => panic!("expected a categorical distribution, got {other:?}"),
    }
    assert_eq!(t0.params.get("units"), Some(&ParamValue::I64(1)));
    assert!(matches!(
        t0.distributions.get("units"),
        Some(Distribution::Int { log: true, .. })
    ));
    let steps: Vec<u64> = t0.intermediates.iter().map(|i| i.step).collect();
    assert_eq!(steps, vec![0, 1, 2, 3, 4]);
    assert_eq!(t0.intermediates[0].values, vec![0.020407021240364375]);
    assert_eq!(t0.intermediates[4].values, vec![0.4204070212403644]);

    // #1 is pruned; its objective is the recorded last intermediate.
    let t1 = storage.get_trial(TrialId::new(1)).unwrap();
    assert_eq!(t1.state, TrialState::Pruned);
    assert_eq!(t1.single_objective_value(), Some(1.6918507257442117));
}

#[test]
fn stepped_distributions_reconstruct_their_step() {
    // The committed fixture carries a stepped Int (`step_size`, step 2) and a
    // stepped Float (`drop`, step 0.1). The reconstruction must preserve each
    // step, not just the bounds — a param snapping to the wrong grid would
    // resample onto different values.
    let (storage, _report) = import_fixture("optuna_single_v1.journal");
    let t0 = storage.get_trial(TrialId::new(0)).unwrap();
    match t0.distributions.get("step_size") {
        Some(Distribution::Int { step, .. }) => assert_eq!(*step, 2),
        other => panic!("expected a stepped Int distribution, got {other:?}"),
    }
    match t0.distributions.get("drop") {
        Some(Distribution::Float {
            step: Some(step), ..
        }) => assert_eq!(*step, 0.1),
        other => panic!("expected a stepped Float distribution, got {other:?}"),
    }
}

#[test]
fn multi_objective_fixture_imports_both_directions() {
    let (storage, report) = import_fixture("optuna_multi_v1.journal");
    assert_eq!(report.studies, 1);
    assert_eq!(report.trials, 3);

    let config = storage.study_config(STUDY).unwrap();
    assert_eq!(config.name(), "multi");
    assert_eq!(
        config.directions(),
        [Direction::Minimize, Direction::Maximize]
    );

    let t0 = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(t0.state, TrialState::Complete);
    assert_eq!(
        t0.objective_value(),
        Some(&[1.1554430377153009, 3.3851476792384334][..])
    );
    // The NSGA-II per-trial system attrs (op 9) are skipped and counted.
    assert!(report.skipped_total() >= 3, "op-9 system attrs are counted");
}

#[test]
fn template_add_trial_fixture_imports_all_states_and_nonfinite() {
    // `study.add_trial` template form: whole-trial CREATE_TRIAL ops, including a
    // failed one, a pruned one with a value, and a non-finite (`Infinity`) one.
    let (storage, _report) = import_fixture("optuna_template_v1.journal");
    let config = storage.study_config(STUDY).unwrap();
    assert_eq!(config.name(), "viatemplate");
    assert_eq!(config.directions(), [Direction::Maximize]);

    // #0 complete: categorical "sgd" (index 1), value 0.9, a two-point curve.
    let t0 = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(t0.state, TrialState::Complete);
    assert_eq!(t0.single_objective_value(), Some(0.9));
    assert_eq!(t0.params.get("opt"), Some(&ParamValue::Cat(1)));
    match t0.distributions.get("opt") {
        Some(Distribution::Cat { choices }) => assert_eq!(choices.label(1), Some("sgd")),
        other => panic!("expected a categorical, got {other:?}"),
    }
    assert_eq!(t0.intermediates.len(), 2);

    // #1 failed (no error text in this fixture), #2 pruned with a value.
    assert_eq!(
        storage.get_trial(TrialId::new(1)).unwrap().state,
        TrialState::Failed
    );
    let t2 = storage.get_trial(TrialId::new(2)).unwrap();
    assert_eq!(t2.state, TrialState::Pruned);
    assert_eq!(t2.single_objective_value(), Some(0.3));

    // #3 complete with a non-finite objective value.
    let t3 = storage.get_trial(TrialId::new(3)).unwrap();
    assert_eq!(t3.state, TrialState::Complete);
    assert_eq!(t3.single_objective_value(), Some(f64::INFINITY));
}

// ------------------------------------------------------------- self round-trip

/// Builds a single-objective study exercising every distribution kind, a pruned
/// trial, an intermediate curve, and non-finite objective values.
fn build_single(storage: Arc<dyn Storage>) -> Study {
    let cfg = StudyConfig::new("rich-single")
        .with_seed(7)
        .with_directions([Direction::Minimize])
        .unwrap();
    let study = Study::builder().storage(storage).create(cfg).unwrap();

    // #0 complete, all four kinds, an intermediate curve.
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
    let _ = ctx.suggest_cat("opt", &["adam", "sgd"]).unwrap();
    let _ = ctx.suggest_bool("norm").unwrap();
    ctx.report(10, &[0.8]).unwrap();
    ctx.report(20, &[0.5]).unwrap();
    study.tell(ctx, 0.42.into()).unwrap();

    // #1 pruned: objective is the last intermediate.
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    ctx.report(10, &[0.9]).unwrap();
    ctx.report(20, &[0.55]).unwrap();
    study.tell_pruned(ctx).unwrap();

    // #2 failed, with an error message.
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_bool("norm").unwrap();
    study.tell_failed(ctx, "diverged: nan loss").unwrap();

    // #3 complete with +inf, #4 complete with NaN (exported as failed).
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    study.tell(ctx, f64::INFINITY.into()).unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    study.tell(ctx, f64::NAN.into()).unwrap();

    study
}

#[test]
fn single_objective_self_round_trips() {
    let src: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = build_single(src);

    let mut buf = Vec::new();
    optuna_compat::export_study(&study, &mut buf).unwrap();

    let dst: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let report = optuna_compat::import_journal(Cursor::new(&buf), dst.as_ref()).unwrap();
    assert_eq!(report.studies, 1);
    assert_eq!(report.trials, 5);

    // Config round-trips (seed and direction restored from atune's study attrs).
    let config = dst.study_config(STUDY).unwrap();
    assert_eq!(config.name(), "rich-single");
    assert_eq!(config.seed(), 7);
    assert_eq!(config.directions(), [Direction::Minimize]);

    let view = study.view().unwrap();
    let originals: Vec<FrozenTrial> = view.all().cloned().collect();
    assert_eq!(originals.len(), 5);
    for original in &originals {
        let imported = dst.get_trial(TrialId::new(original.number.get())).unwrap();
        // A NaN objective exports as Optuna's `FAIL`, as Optuna's own `tell`
        // records it. Its `atune:` degradation attributes are
        // reserved, so the import does not restore them as user attributes.
        if original
            .objective_value()
            .is_some_and(|values| values.iter().any(|value| value.is_nan()))
        {
            assert_eq!(
                imported.state,
                TrialState::Failed,
                "state of #{}",
                original.number.get()
            );
            assert_eq!(imported.objective_value(), None);
            continue;
        }
        assert_eq!(
            imported.state,
            original.state,
            "state of #{}",
            original.number.get()
        );

        // Params round-trip exactly (categorical index, bool, int, float).
        assert_eq!(
            imported.params,
            original.params,
            "params of #{}",
            original.number.get()
        );

        // Objective value round-trips, non-finite included.
        match (imported.objective_value(), original.objective_value()) {
            (Some(got), Some(want)) => {
                assert_eq!(got.len(), want.len());
                let objective_values = got.iter().zip(want);
                for (g, w) in objective_values {
                    assert!(
                        same(*g, *w),
                        "value of #{}: {g} vs {w}",
                        original.number.get()
                    );
                }
            }
            (None, None) => {}
            (g, w) => panic!(
                "objective mismatch on #{}: {g:?} vs {w:?}",
                original.number.get()
            ),
        }

        // Intermediate curve round-trips.
        assert_eq!(
            imported.intermediates,
            original.intermediates,
            "intermediates of #{}",
            original.number.get()
        );
    }

    // The failed trial keeps its error text.
    let failed = originals
        .iter()
        .find(|t| t.state == TrialState::Failed)
        .unwrap();
    let imported_failed = dst.get_trial(TrialId::new(failed.number.get())).unwrap();
    assert_eq!(imported_failed.error.as_deref(), Some("diverged: nan loss"));
}

#[test]
fn multi_objective_self_round_trips() {
    let src: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let cfg = StudyConfig::new("rich-multi")
        .with_seed(1)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap()
        .with_metric_names(["loss", "reward"])
        .unwrap();
    let study = Study::builder().storage(src).create(cfg).unwrap();
    for values in [[0.1, 9.0], [0.2, f64::NEG_INFINITY]] {
        let mut ctx = study.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-4..=1e-1, Scale::Log).unwrap();
        study.tell(ctx, values.to_vec().into()).unwrap();
    }

    let mut buf = Vec::new();
    optuna_compat::export_study(&study, &mut buf).unwrap();

    let dst: Arc<dyn Storage> = Arc::new(MemStorage::new());
    optuna_compat::import_journal(Cursor::new(&buf), dst.as_ref()).unwrap();

    let config = dst.study_config(STUDY).unwrap();
    assert_eq!(
        config.directions(),
        [Direction::Minimize, Direction::Maximize]
    );
    assert_eq!(
        config.metric_names(),
        Some(&["loss".to_owned(), "reward".to_owned()][..])
    );

    let view = study.view().unwrap();
    for original in view.all() {
        let imported = dst.get_trial(TrialId::new(original.number.get())).unwrap();
        let (got, want) = (
            imported.objective_value().unwrap(),
            original.objective_value().unwrap(),
        );
        assert_eq!(got.len(), 2);
        let objective_values = got.iter().zip(want);
        for (g, w) in objective_values {
            assert!(same(*g, *w), "value of #{}", original.number.get());
        }
    }
}

#[test]
fn seed_protocol_and_resource_unit_round_trip() {
    // A non-default multi-seed protocol and a non-`Steps` resource unit travel
    // as the `atune:seed_protocol` / `atune:resource_unit` study attrs; both
    // must survive export → import (exercising `parse_seed_protocol`,
    // `parse_aggregate` and the non-default `resource_unit` arm).
    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_test_seeds(2)
        .with_aggregate(Aggregate::MeanMinusStd(0.25));
    let cfg = StudyConfig::new("seeded")
        .with_seed(11)
        .with_directions([Direction::Minimize])
        .unwrap()
        .with_resource_unit(ResourceUnit::Episodes)
        .with_seed_protocol(protocol);
    let src: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = Study::builder().storage(src).create(cfg).unwrap();

    let mut buf = Vec::new();
    optuna_compat::export_study(&study, &mut buf).unwrap();

    let dst: Arc<dyn Storage> = Arc::new(MemStorage::new());
    optuna_compat::import_journal(Cursor::new(&buf), dst.as_ref()).unwrap();

    let config = dst.study_config(STUDY).unwrap();
    assert_eq!(config.resource_unit(), &ResourceUnit::Episodes);
    let got = config.seed_protocol();
    assert_eq!(got.tune_seeds(), 3);
    assert_eq!(got.test_seeds(), 2);
    assert_eq!(got.aggregate(), Aggregate::MeanMinusStd(0.25));
}

#[test]
fn categorical_choice_set_survives_the_round_trip() {
    // A pure categorical study: the choice *labels* (not just the index) must
    // reconstruct, since atune categoricals are by label.
    let src: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(src)
        .create(StudyConfig::new("cats"))
        .unwrap();
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_cat("algo", &["ppo", "sac", "td3"]).unwrap();
    study.tell(ctx, 1.0.into()).unwrap();

    let mut buf = Vec::new();
    optuna_compat::export_study(&study, &mut buf).unwrap();
    let dst: Arc<dyn Storage> = Arc::new(MemStorage::new());
    optuna_compat::import_journal(Cursor::new(&buf), dst.as_ref()).unwrap();

    let trial = dst.get_trial(TrialId::new(0)).unwrap();
    match trial.distributions.get("algo") {
        Some(Distribution::Cat { choices }) => {
            assert_eq!(
                *choices,
                CatChoices::try_new(["ppo", "sac", "td3"]).unwrap()
            );
        }
        other => panic!("expected a categorical, got {other:?}"),
    }
}

#[test]
fn typed_categorical_choices_survive_the_round_trip() {
    // typed choices export as their scalars and import with the same
    // payloads under Python's `str()` labels, which are what a Python study
    // records for them.
    let typed = CatChoices::try_new_with_typed_choices([
        ("32", CatChoiceValue::I64(32)),
        ("1e-05", CatChoiceValue::F64(1e-5)),
        ("False", CatChoiceValue::Bool(false)),
        ("64", CatChoiceValue::String("64".to_owned())),
    ])
    .unwrap();
    let src: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(src)
        .create(StudyConfig::new("typed"))
        .unwrap();
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx
        .suggest(
            "width",
            &Distribution::new_with_categorical_choices(typed.clone()),
        )
        .unwrap();
    study.tell(ctx, 1.0.into()).unwrap();

    let mut buf = Vec::new();
    optuna_compat::export_study(&study, &mut buf).unwrap();
    let dst: Arc<dyn Storage> = Arc::new(MemStorage::new());
    optuna_compat::import_journal(Cursor::new(&buf), dst.as_ref()).unwrap();

    let trial = dst.get_trial(TrialId::new(0)).unwrap();
    match trial.distributions.get("width") {
        Some(Distribution::Cat { choices }) => assert_eq!(*choices, typed),
        other => panic!("expected a categorical, got {other:?}"),
    }
}

// ------------------------------------------------------------------- CLI import

#[test]
fn cli_import_reports_counts_and_persists() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("out.atj");

    // Import a committed fixture into a durable `.atj` and check the report.
    let output = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .arg("import")
        .arg(fixture("optuna_single_v1.journal"))
        .arg("--storage")
        .arg(&atj)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("1 study"), "reports study count: {stdout}");
    assert!(stdout.contains("3 trials"), "reports trial count: {stdout}");

    // The study persisted: a plain `atune trials` reads it back.
    let trials = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["trials", "--study"])
        .arg(&atj)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(trials.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&trials.stdout).unwrap();
    assert_eq!(
        parsed.as_array().map(Vec::len),
        Some(3),
        "three trials read back from the imported journal"
    );
}

#[test]
fn cli_import_of_missing_journal_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .arg("import")
        .arg(dir.path().join("nope.journal"))
        .arg("--storage")
        .arg(":memory:")
        .assert()
        .failure()
        .code(2);
}

// ------------------------------------------------------------ real optuna 5.0

#[test]
#[ignore = "requires Optuna 5.1.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
fn optuna_5_1_optimize_journal_imports() {
    let dir = tempfile::tempdir().unwrap();
    let journal = dir.path().join("opt.journal");

    // Generate a fresh Optuna journal with the real optimizer (granular form).
    let script = r#"
import optuna, sys
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
path = sys.argv[1]
storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(path))
study = optuna.create_study(study_name="fromoptuna", direction="minimize", storage=storage)
def objective(t):
    x = t.suggest_float("x", 1e-5, 1e-1, log=True)
    n = t.suggest_int("n", 1, 100)
    c = t.suggest_categorical("c", ["a", "b", "c"])
    t.report(0.5, step=0)
    return x + n
study.optimize(objective, n_trials=6)
"#;
    let status = Command::new(interop_support::pinned_python())
        .arg("-c")
        .arg(script)
        .arg(&journal)
        .status()
        .expect("run python3");
    assert!(status.success(), "python failed to write the journal");

    let text = fs::read_to_string(&journal).unwrap();
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let report =
        optuna_compat::import_journal(Cursor::new(text.into_bytes()), storage.as_ref()).unwrap();
    eprintln!(
        "imported {} trials from real optuna ({} entries skipped)",
        report.trials,
        report.skipped_total()
    );

    assert_eq!(report.studies, 1);
    assert_eq!(report.trials, 6);
    let config = storage.study_config(STUDY).unwrap();
    assert_eq!(config.name(), "fromoptuna");
    assert_eq!(config.directions(), [Direction::Minimize]);

    // Spot-check the first trial: three params of the right kinds, complete.
    let t0 = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(t0.state, TrialState::Complete);
    assert!(matches!(t0.params.get("x"), Some(ParamValue::F64(_))));
    assert!(matches!(t0.params.get("n"), Some(ParamValue::I64(_))));
    assert!(matches!(t0.params.get("c"), Some(ParamValue::Cat(_))));
    assert!(t0.single_objective_value().is_some());
    // The reported intermediate survived.
    assert_eq!(t0.intermediates.first().map(|i| i.step), Some(0));
}

/// Writes a journal (path `argv[1]`) holding operations Optuna 5.1.0 appends
/// but its own replay rejects, then prints Optuna's read-back of it as JSON.
const REJECTED_OPERATIONS_SCRIPT: &str = r#"
import json, sys
import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.exceptions import UpdateFinishedTrialError
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
path = sys.argv[1]
def open_storage():
    return optuna.storages.JournalStorage(JournalFileBackend(path))
storage = open_storage()
def objective(t):
    return t.suggest_float("x", 0.0, 1.0)
a = optuna.create_study(study_name="a", storage=storage)
a.optimize(objective, n_trials=2)
optuna.create_study(study_name="a", storage=storage, load_if_exists=True)
gone = optuna.create_study(study_name="gone", storage=storage)
optuna.delete_study(study_name="gone", storage=storage)
try:
    storage.create_new_trial(gone._study_id)
except KeyError:
    pass
b = optuna.create_study(study_name="b", direction="maximize", storage=storage)
b.optimize(objective, n_trials=3)
t = b.ask()
storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
for late in (
    lambda: storage.set_trial_state_values(t._trial_id, TrialState.COMPLETE, [1.0]),
    lambda: storage.set_trial_intermediate_value(t._trial_id, 1, 0.5),
    lambda: storage.set_trial_user_attr(t._trial_id, "late", 1),
    lambda: storage.set_trial_param(t._trial_id, "z", 0.5, FloatDistribution(0.0, 1.0)),
):
    try:
        late()
    except UpdateFinishedTrialError:
        pass
t = b.ask()
try:
    storage.set_trial_param(t._trial_id, "x", 3, IntDistribution(0, 10))
except ValueError:
    pass
b.tell(t, 0.5)
reader = open_storage()
print(json.dumps([
    {
        "name": s.study_name,
        "maximize": [d == optuna.study.StudyDirection.MAXIMIZE for d in s.directions],
        "trials": [
            {
                "state": tr.state.name,
                "values": tr.values,
                "params": sorted(tr.params),
                "steps": sorted(tr.intermediate_values),
                "user_attrs": sorted(tr.user_attrs),
            }
            for tr in reader.get_all_trials(s._study_id)
        ],
    }
    for s in reader.get_all_studies()
]))
"#;

/// A journal holding the operations Optuna 5.1.0 appends but its
/// own replay rejects — a `load_if_exists` resume, a trial of a deleted study,
/// updates after a finish, an incompatible parameter — imports as Optuna itself
/// reads it back.
#[test]
#[ignore = "requires Optuna 5.1.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
fn optuna_5_1_rejected_operations_import_as_optuna_replays_them() {
    let dir = tempfile::tempdir().unwrap();
    let journal = dir.path().join("replay.journal");
    let output = Command::new(interop_support::pinned_python())
        .arg("-c")
        .arg(REJECTED_OPERATIONS_SCRIPT)
        .arg(&journal)
        .output()
        .expect("run python3");
    assert!(
        output.status.success(),
        "python failed to write the journal: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let optuna_view: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();

    let text = fs::read_to_string(&journal).unwrap();
    let storage = MemStorage::new();
    optuna_compat::import_journal(Cursor::new(text.into_bytes()), &storage).unwrap();
    let atune_view = imported_view(&storage);

    let names: Vec<_> = atune_view.iter().map(|study| &study["name"]).collect();
    assert_eq!(names, ["a", "b"]);
    assert_eq!(serde_json::Value::Array(atune_view), optuna_view);
}

/// The imported studies in the shape `REJECTED_OPERATIONS_SCRIPT` prints.
fn imported_view(storage: &MemStorage) -> Vec<serde_json::Value> {
    let mut atune_view = Vec::new();
    for study in 0..storage.study_count().unwrap() {
        let config = storage
            .study_config(StudyId::new(u64::try_from(study).unwrap()))
            .unwrap();
        atune_view.push(serde_json::json!({
            "name": config.name(),
            "maximize": config
                .directions()
                .iter()
                .map(|direction| *direction == Direction::Maximize)
                .collect::<Vec<_>>(),
            "trials": [],
        }));
    }
    for id in 0..storage.trial_count().unwrap() {
        let trial = storage
            .get_trial(TrialId::new(u64::try_from(id).unwrap()))
            .unwrap();
        let state = match trial.state {
            TrialState::Complete => "COMPLETE",
            TrialState::Pruned => "PRUNED",
            TrialState::Failed => "FAIL",
            TrialState::Waiting => "WAITING",
            // An unfinished Optuna trial imports paused.
            TrialState::Running | TrialState::Paused => "RUNNING",
        };
        let study = usize::try_from(trial.study.get()).unwrap();
        atune_view[study]["trials"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "state": state,
                "values": trial.values,
                "params": trial.params.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>(),
                "steps": trial.intermediates.iter().map(|i| i.step).collect::<Vec<_>>(),
                "user_attrs": trial.user_attrs.keys().cloned().collect::<Vec<_>>(),
            }));
    }
    atune_view
}

/// Pins source bytes before importing them.
fn assert_fixture_sha256(name: &str, expected: &str) {
    use sha2::{Digest, Sha256};
    let bytes = fs::read(fixture(name)).expect("read fixture");
    let digest = Sha256::digest(&bytes)
        .iter()
        .fold(String::new(), |mut hex, byte| {
            use std::fmt::Write as _;
            let _ = write!(hex, "{byte:02x}");
            hex
        });
    assert_eq!(digest, expected, "fixture {name} changed");
}

fn assert_constrained_fixture(
    name: &str,
    origin: &str,
    xs: &[f64],
    ns: &[i64],
    kinds: Option<&[&str]>,
    values: &[[f64; 2]],
) -> ImportReport {
    let (storage, report) = import_fixture(name);
    assert_eq!(
        (
            report.studies,
            report.parsed,
            report.committed,
            report.trials
        ),
        (1, 4, 4, 4)
    );
    let config = storage.study_config(STUDY).unwrap();
    assert_eq!(
        config.name(),
        if kinds.is_some() {
            "optuna5-constrained"
        } else {
            "rustuna-constrained"
        }
    );
    assert_eq!(
        config.directions(),
        [Direction::Minimize, Direction::Maximize]
    );
    assert_eq!(
        storage.study_user_attrs(STUDY).unwrap(),
        serde_json::from_value(serde_json::json!({"origin": origin})).unwrap()
    );
    let reader = StudyReader::try_new(storage, STUDY).unwrap();
    let snapshot = reader.snapshot();
    let view = snapshot.view();
    let numbered_trials = view.all().enumerate();
    for (i, trial) in numbered_trials {
        assert_eq!(trial.number.get(), u64::try_from(i).unwrap());
        assert_eq!(trial.state, TrialState::Complete);
        assert_eq!(*trial.params.get("x").unwrap(), ParamValue::F64(xs[i]));
        assert_eq!(*trial.params.get("n").unwrap(), ParamValue::I64(ns[i]));
        assert_eq!(trial.params.len(), if kinds.is_some() { 3 } else { 2 });
        if let Some(kinds) = kinds {
            let Distribution::Cat { choices } = &trial.distributions["kind"] else {
                panic!("categorical distribution");
            };
            assert_eq!(
                choices.label(trial.params.get("kind").unwrap().as_cat().unwrap()),
                Some(kinds[i])
            );
        }
        assert_eq!(trial.objective_value(), Some(&values[i][..]));
        assert_eq!(
            trial.user_attrs,
            serde_json::from_value(serde_json::json!({"note": format!("t{i}")})).unwrap()
        );
        // Named c0 then c1: the documented lexical suffix order.
        let n = i32::try_from(ns[i]).unwrap();
        assert_eq!(trial.constraints, vec![xs[i] - 1.0, 0.5 - f64::from(n)]);
    }
    report
}

#[test]
fn optuna5_constrained_fixture_is_pinned_and_imports() {
    let name = "optuna5_constrained_v1.journal";
    assert_fixture_sha256(
        name,
        "bdf4f9ba7e896d41b00d70a6e485c45dc39dfa8e095f498ad0326f2edd4dcf15",
    );
    let report = assert_constrained_fixture(
        name,
        "optuna 5.0.0",
        &[
            -1.6947668425041713,
            1.9119580479864107,
            -0.9262440795925153,
            -0.47623546740584644,
        ],
        &[4, 3, 2, 1],
        Some(&["b", "a", "b", "b"]),
        &[
            [2.8722346504515586, 5.0],
            [3.655583577260006, 3.0],
            [0.8579280949801859, 3.0],
            [0.226800220415265, 2.0],
        ],
    );
    assert_eq!(report.skipped_total(), 0);
    assert_eq!(report.incompatible, 0);
}

#[test]
fn rustuna_constrained_fixture_keeps_discarded_trial_and_ignores_dummies() {
    let name = "rustuna_constrained_v1.journal";
    assert_fixture_sha256(
        name,
        "c26fdd57ad2b1e88cf021ee9b07f036b482bb189b1d267e7ea6d35756827d6eb",
    );
    let report = assert_constrained_fixture(
        name,
        "rustuna 0.1.1",
        &[
            -1.8787305565395949,
            -1.42943137319691,
            -0.9100108913903266,
            -1.4991176468599354,
        ],
        &[2, 3, 2, 1],
        None,
        &[
            [3.5296285040755757, 2.0],
            [2.0432740506796034, 3.0],
            [0.8281198224490168, 2.0],
            [2.24735371912687, 1.0],
        ],
    );
    assert_eq!(report.skipped_total(), 1);
    assert_eq!(report.incompatible, 0);
    assert!(
        report
            .skipped_notes()
            .iter()
            .any(|note| note.contains("DISCARD_TRIALS (op 10)") && note.contains("trials kept"))
    );
}
