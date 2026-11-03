use std::path::Path;

use atune_core::error::Result;
use atune_core::study::{Study, StudyReader};

use super::super::ExportTrial;
use super::writer;

/// Reads a study through its handle and writes it as an Optuna RDB-sqlite file.
///
/// The RDB counterpart of [`export_study`](super::super::export_study): it takes one
/// canonical hydrated study snapshot for the trials and each trial's per-seed
/// fan, then writes a fresh sqlite database Optuna's `RDBStorage` opens
/// directly. `path` is **replaced** if it exists (the same truncate-on-write
/// contract `--optuna <file>` has), because Optuna's loader expects to own the
/// schema and `CREATE TABLE` would fail against a populated file.
///
/// # Errors
///
/// [`atune_core::error::Error::Storage`] on a backend read fault, on any sqlite error while creating
/// the schema or inserting a row, or if an existing file at `path` cannot be
/// replaced; [`atune_core::error::Error::NotFound`] if the study or a trial vanished mid-export.
pub fn export_study_rdb(study: &Study, path: impl AsRef<Path>) -> Result<()> {
    let config = study.config();
    let user_attrs = study.user_attrs()?;
    let snapshot = study.snapshot()?;
    let view = snapshot.view();

    // `all()` is already ordered by trial number; the writer borrows each trial
    // and its fan straight from the snapshot (mirrors `export_study`).
    let exports: Vec<ExportTrial<'_>> = view
        .all()
        .map(|trial| ExportTrial::new(trial, snapshot.trial_fan(trial.id)))
        .collect();

    writer::write_rdb_with_provenance(
        path.as_ref(),
        study.backing_paths(),
        config,
        &user_attrs,
        &exports,
    )
}

/// Reads a non-recovering [`StudyReader`] and writes the observer snapshot to
/// an Optuna RDB-sqlite database. The source backend is queried only; the
/// destination is the explicitly requested export file.
///
/// # Errors
///
/// [`atune_core::error::Error::Storage`] on a source read fault, or while replacing/writing the
/// destination database.
pub fn export_reader_rdb(reader: &StudyReader, path: impl AsRef<Path>) -> Result<()> {
    let config = reader.config();
    let user_attrs = reader.user_attrs()?;
    let snapshot = reader.snapshot();
    let view = snapshot.view();
    let exports: Vec<ExportTrial<'_>> = view
        .all()
        .map(|trial| ExportTrial::new(trial, snapshot.trial_fan(trial.id)))
        .collect();

    writer::write_rdb_with_provenance(
        path.as_ref(),
        reader.backing_paths(),
        config,
        &user_attrs,
        &exports,
    )
}

#[cfg(test)]
#[expect(clippy::too_many_lines, reason = "a test reads back many columns")]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::Arc;

    use crate::test_support::TempDir;

    use atune_core::UserAttrs;
    use atune_core::clock::ManualClock;
    use atune_core::space::{CatChoiceValue, Distribution, ParamValue, Scale};
    use atune_core::storage::MemStorage;
    use atune_core::study::{Direction, Study, StudyConfig};
    use atune_core::trial::FrozenTrial;
    use rusqlite::Connection;
    use serde_json::Value;

    use super::super::writer::write_rdb;
    use super::{ExportTrial, export_study_rdb};

    /// 2021-01-01T00:00:00Z in millis — a fixed, nonzero clock so datetimes are
    /// deterministic and never `NULL`.
    const FIXED_MILLIS: u64 = 1_609_459_200_000;

    /// A fresh directory, removed with the database's sidecar files when the
    /// returned guard drops, and the database path inside it.
    fn temp_db(tag: &str) -> (TempDir, PathBuf) {
        let dir = TempDir::new(&format!("rdb-{tag}"));
        let path = dir.join("study.db");
        (dir, path)
    }

    /// A study on a `MemStorage` with a fixed clock (real, nonzero timestamps).
    fn study(cfg: StudyConfig) -> Study {
        let storage = Arc::new(MemStorage::new_with_clock(Arc::new(ManualClock::new(
            FIXED_MILLIS,
        ))));
        Study::builder().storage(storage).create(cfg).unwrap()
    }

    /// A public Study report path with exactly the requested intermediate steps.
    fn study_with_intermediate_steps(name: &str, steps: &[u64]) -> Study {
        let s = study(
            StudyConfig::new(name)
                .with_directions([Direction::Minimize])
                .unwrap(),
        );
        let mut ctx = s.ask().unwrap().unwrap();
        for &step in steps {
            ctx.report(step, &[0.5]).unwrap();
        }
        s.tell(ctx, 1.0.into()).unwrap();
        s
    }

    /// Builds a single-objective study covering every distribution kind, with a
    /// complete/intermediate trial, a pruned trial and a failed trial.
    fn single_objective() -> Study {
        let s = study(
            StudyConfig::new("rdb-single")
                .with_seed(7)
                .with_directions([Direction::Minimize])
                .unwrap(),
        );
        // #0 complete, all four kinds, an intermediate curve.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
        let _ = ctx.suggest_cat("opt", &["adam", "sgd"]).unwrap();
        // Typed choices export as their scalars.
        let width = Distribution::new_with_categorical_choices(
            atune_core::space::CatChoices::try_new_with_typed_choices([
                ("32", CatChoiceValue::I64(32)),
                ("0.5", CatChoiceValue::F64(0.5)),
            ])
            .unwrap(),
        );
        let _ = ctx.suggest("width", &width).unwrap();
        let _ = ctx.suggest_bool("norm").unwrap();
        ctx.report(10, &[0.8]).unwrap();
        ctx.report(20, &[0.5]).unwrap();
        s.tell(ctx, 0.42.into()).unwrap();
        // #1 pruned: value is the last intermediate.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        ctx.report(10, &[0.9]).unwrap();
        ctx.report(20, &[0.55]).unwrap();
        s.tell_pruned(ctx).unwrap();
        // #2 failed, with an error.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        s.tell_failed(ctx, "diverged: nan loss").unwrap();
        s
    }

    /// A trial's params as their Optuna *external* representation — categorical by
    /// typed payload, bool as a JSON boolean, numerics as numbers (what Optuna
    /// reads back).
    fn external_params(trial: &FrozenTrial) -> Value {
        let mut map = serde_json::Map::new();
        for (name, value) in &trial.params {
            let json = match value {
                ParamValue::F64(v) => serde_json::json!(v),
                ParamValue::I64(v) => serde_json::json!(v),
                ParamValue::Bool(b) => serde_json::json!(b),
                ParamValue::Cat(index) => match trial.distributions.get(name) {
                    Some(Distribution::Cat { choices }) => match choices.value(*index).unwrap() {
                        CatChoiceValue::Bool(value) => serde_json::json!(value),
                        CatChoiceValue::I64(value) => serde_json::json!(value),
                        CatChoiceValue::F64(value) => serde_json::json!(value),
                        CatChoiceValue::String(value) => serde_json::json!(value),
                    },
                    _ => panic!("categorical param without a Cat distribution"),
                },
            };
            map.insert(name.clone(), json);
        }
        Value::Object(map)
    }

    /// A MINIMIZE+MAXIMIZE study with a categorical, an intermediate curve, and a
    /// trial whose two objective values are `+inf` / `-inf`.
    fn multi_objective() -> Study {
        let s = study(
            StudyConfig::new("rdb-multi")
                .with_seed(1)
                .with_directions([Direction::Minimize, Direction::Maximize])
                .unwrap()
                .with_metric_names(["loss", "reward"])
                .unwrap(),
        );
        // #0 complete, categorical param + objective-0 intermediate curve.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_cat("opt", &["adam", "sgd", "rmsprop"]).unwrap();
        ctx.report(10, &[0.3]).unwrap();
        ctx.report(20, &[0.5]).unwrap();
        s.tell(ctx, vec![1.0, 2.0].into()).unwrap();
        // #1 complete, non-finite objectives (+inf on obj0, -inf on obj1).
        let ctx = s.ask().unwrap().unwrap();
        s.tell(ctx, vec![f64::INFINITY, f64::NEG_INFINITY].into())
            .unwrap();
        s
    }

    /// A single-objective study with the two `NaN` shapes: #0 has a `NaN`
    /// **objective** (must export as `FAIL` with no value row), #1 has a finite
    /// objective but a `NaN` **intermediate** on its curve (must use Optuna's
    /// native `NAN` variant while staying `COMPLETE`).
    fn nan_study() -> Study {
        let s = study(
            StudyConfig::new("rdb-nan")
                .with_seed(3)
                .with_directions([Direction::Minimize])
                .unwrap(),
        );
        // #0: a NaN objective — unrepresentable in Optuna's `trial_values`.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        s.tell(ctx, f64::NAN.into()).unwrap();
        // #1: a finite objective, but a NaN intermediate at step 10.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        ctx.report(10, &[f64::NAN]).unwrap();
        ctx.report(20, &[0.5]).unwrap();
        s.tell(ctx, 0.5.into()).unwrap();
        s
    }

    #[test]
    fn rdb_intermediate_step_i64_max_is_preserved() {
        let (_dir, path) = temp_db("step_i64_max");
        let study = study_with_intermediate_steps("step-i64-max", &[i64::MAX as u64]);

        export_study_rdb(&study, &path).unwrap();
        let conn = Connection::open(&path).unwrap();
        let step: i64 = conn
            .query_row("SELECT step FROM trial_intermediate_values", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(step, i64::MAX);

        drop(conn);
    }

    #[test]
    fn rdb_intermediate_steps_above_i64_max_refuse_without_publishing() {
        for (tag, step) in [
            ("step_i64_max_plus_one", i64::MAX as u64 + 1),
            ("step_u64_max", u64::MAX),
        ] {
            let study = study_with_intermediate_steps(tag, &[step]);

            let (_new_dir, new_path) = temp_db(&format!("{tag}_new"));
            let error = export_study_rdb(&study, &new_path).unwrap_err();
            assert!(
                matches!(&error, atune_core::Error::Storage(reason)
                    if reason.contains("intermediate step")
                        && reason.contains(&step.to_string())),
                "step {step} must return an explicit representability error: {error}"
            );
            assert!(
                !new_path.exists(),
                "step {step} must be refused without creating an output: {error}"
            );

            let (_existing_dir, existing_path) = temp_db(&format!("{tag}_existing"));
            let original = b"preserve existing RDB output";
            std::fs::write(&existing_path, original).unwrap();
            let error = export_study_rdb(&study, &existing_path).unwrap_err();
            assert_eq!(
                std::fs::read(&existing_path).unwrap(),
                original,
                "step {step} refusal must preserve the existing output: {error}"
            );
        }
    }

    #[test]
    fn rdb_intermediate_step_clamp_collision_refuses_and_preserves_output() {
        let (_dir, path) = temp_db("step_clamp_collision");
        let original = b"preserve existing RDB output";
        std::fs::write(&path, original).unwrap();
        let study = study_with_intermediate_steps(
            "step-clamp-collision",
            &[i64::MAX as u64, i64::MAX as u64 + 1],
        );

        let error = export_study_rdb(&study, &path).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("intermediate step 9223372036854775808"),
            "collision must be refused as an invalid intermediate step: {error}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }

    #[test]
    fn schema_and_version_stamps_match_optuna() {
        let (_dir, path) = temp_db("schema");
        export_study_rdb(&single_objective(), &path).unwrap();
        let conn = Connection::open(&path).unwrap();

        // Every table Optuna 5.0.0 writes is present.
        let mut tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        tables.sort();
        for expected in [
            "alembic_version",
            "studies",
            "study_directions",
            "study_system_attributes",
            "study_user_attributes",
            "trial_heartbeats",
            "trial_intermediate_values",
            "trial_params",
            "trial_system_attributes",
            "trial_user_attributes",
            "trial_values",
            "trials",
            "version_info",
        ] {
            assert!(
                tables.contains(&expected.to_owned()),
                "missing table {expected}"
            );
        }

        // The two indexes Optuna declares.
        let indexes: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'ix_%'")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert!(indexes.contains(&"ix_studies_study_name".to_owned()));
        assert!(indexes.contains(&"ix_trials_study_id".to_owned()));

        // Key columns of the trials table.
        let cols: Vec<String> = conn
            .prepare("SELECT name FROM pragma_table_info('trials')")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        for expected in [
            "trial_id",
            "number",
            "study_id",
            "state",
            "datetime_start",
            "datetime_complete",
        ] {
            assert!(
                cols.contains(&expected.to_owned()),
                "trials missing column {expected}"
            );
        }

        // The version stamps Optuna checks.
        let (schema_version, library_version): (i64, String) = conn
            .query_row(
                "SELECT schema_version, library_version FROM version_info WHERE version_info_id = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(schema_version, 12);
        assert_eq!(library_version, "5.0.0");
        let alembic: String = conn
            .query_row("SELECT version_num FROM alembic_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(alembic, "v3.2.0.a");

        // studies is 1-based; datetimes use the space separator.
        let (study_id, name): (i64, String) = conn
            .query_row("SELECT study_id, study_name FROM studies", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .unwrap();
        assert_eq!(study_id, 1);
        assert_eq!(name, "rdb-single");
        let start: String = conn
            .query_row(
                "SELECT datetime_start FROM trials WHERE number = 0",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(start, "2021-01-01 00:00:00.000000");

        // The pruned trial's value is its last intermediate (Optuna's rule).
        let pruned_value: f64 = conn
            .query_row(
                "SELECT v.value FROM trial_values v JOIN trials t ON t.trial_id = v.trial_id \
                 WHERE t.number = 1 AND v.objective = 0",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(pruned_value, 0.55);
        // States are stored as names.
        let states: Vec<String> = conn
            .prepare("SELECT state FROM trials ORDER BY number")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(states, ["COMPLETE", "PRUNED", "FAIL"]);
        // The failed trial keeps its error under an `atune:` user attr.
        let error: String = conn
            .query_row(
                "SELECT a.value_json FROM trial_user_attributes a \
                 JOIN trials t ON t.trial_id = a.trial_id \
                 WHERE t.number = 2 AND a.\"key\" = 'atune:error'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(error, "\"diverged: nan loss\"");
    }

    #[test]
    fn rdb_preserves_user_json_and_rejects_reserved_collisions() {
        let s = study(StudyConfig::new("rdb-attrs"));
        s.set_user_attr(
            "dataset",
            serde_json::json!({"sha": "abc", "folds": [1, 2]}),
        )
        .unwrap();
        let mut ctx = s.ask().unwrap().unwrap();
        ctx.set_user_attr("note", serde_json::json!([true, null, 3]))
            .unwrap();
        s.tell(ctx, 1.0.into()).unwrap();

        let (_dir, path) = temp_db("attrs");
        export_study_rdb(&s, &path).unwrap();
        let conn = Connection::open(&path).unwrap();
        let study_json: String = conn
            .query_row(
                "SELECT value_json FROM study_user_attributes WHERE \"key\" = 'dataset'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let trial_json: String = conn
            .query_row(
                "SELECT value_json FROM trial_user_attributes WHERE \"key\" = 'note'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&study_json).unwrap(),
            serde_json::json!({"sha": "abc", "folds": [1, 2]})
        );
        assert_eq!(
            serde_json::from_str::<Value>(&trial_json).unwrap(),
            serde_json::json!([true, null, 3])
        );
        drop(conn);

        let mut forged = FrozenTrial::new(
            atune_core::id::TrialId::new(1),
            atune_core::id::TrialNumber::new(0),
            atune_core::id::StudyId::new(0),
            0,
        );
        forged
            .user_attrs
            .insert("atune:error".into(), serde_json::json!("spoofed"));
        let (_dir, path) = temp_db("attrs-collision");
        let config = StudyConfig::new("collision");
        let error = write_rdb(
            &path,
            &config,
            &UserAttrs::new(),
            &[ExportTrial::new(&forged, None)],
        )
        .unwrap_err();
        assert!(matches!(error, atune_core::Error::Conflict(_)));
        assert!(
            !path.exists(),
            "validation must happen before destination creation"
        );
    }

    #[test]
    fn invalid_attrs_leave_existing_rdb_output_intact() {
        let (_dir, path) = temp_db("attrs-existing");
        let original = b"keep this database";
        std::fs::write(&path, original).unwrap();

        let mut forged = FrozenTrial::new(
            atune_core::id::TrialId::new(1),
            atune_core::id::TrialNumber::new(0),
            atune_core::id::StudyId::new(0),
            0,
        );
        forged
            .user_attrs
            .insert("atune:invalid".into(), serde_json::json!(true));
        let config = StudyConfig::new("collision-existing");
        let error = write_rdb(
            &path,
            &config,
            &UserAttrs::new(),
            &[ExportTrial::new(&forged, None)],
        )
        .unwrap_err();
        assert!(matches!(error, atune_core::Error::Conflict(_)));
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }

    #[test]
    fn value_and_enum_encoding() {
        let (_dir, path) = temp_db("encoding");
        export_study_rdb(&multi_objective(), &path).unwrap();
        let conn = Connection::open(&path).unwrap();

        // Directions are stored as names, one row per objective.
        let directions: Vec<(i64, String)> = conn
            .prepare("SELECT objective, direction FROM study_directions ORDER BY objective")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            directions,
            [(0, "MINIMIZE".to_owned()), (1, "MAXIMIZE".to_owned())]
        );

        // A categorical param: internal value = choice index, distribution json
        // is the shared Optuna document.
        let (param_value, dist_json): (f64, String) = conn
            .query_row(
                "SELECT param_value, distribution_json FROM trial_params WHERE param_name = 'opt'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(
            param_value.fract(),
            0.0,
            "categorical internal repr is an index"
        );
        let doc: Value = serde_json::from_str(&dist_json).unwrap();
        assert_eq!(doc["name"], "CategoricalDistribution");
        assert_eq!(
            doc["attributes"]["choices"],
            serde_json::json!(["adam", "sgd", "rmsprop"])
        );

        // Objective-0 intermediate curve.
        let curve: Vec<(i64, f64, String)> = conn
            .prepare(
                "SELECT step, intermediate_value, intermediate_value_type \
                 FROM trial_intermediate_values ORDER BY step",
            )
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            curve,
            [
                (10, 0.3, "FINITE".to_owned()),
                (20, 0.5, "FINITE".to_owned())
            ]
        );

        // The non-finite trial: +inf → (NULL, INF_POS), -inf → (NULL, INF_NEG).
        let nonfinite: Vec<(i64, Option<f64>, String)> = conn
            .prepare(
                "SELECT v.objective, v.value, v.value_type FROM trial_values v \
                 JOIN trials t ON t.trial_id = v.trial_id WHERE t.number = 1 ORDER BY v.objective",
            )
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            nonfinite,
            [
                (0, None, "INF_POS".to_owned()),
                (1, None, "INF_NEG".to_owned())
            ]
        );
    }

    #[test]
    fn canonical_constraints_are_system_attrs_and_rdb_times_stay_naive_utc() {
        let study = single_objective();
        let mut ctx = study.ask().unwrap().unwrap();
        ctx.record_constraints(&[-1.5, 0.25]).unwrap();
        study.tell(ctx, 0.1.into()).unwrap();
        let (_dir, path) = temp_db("constraints");
        export_study_rdb(&study, &path).unwrap();
        let conn = Connection::open(&path).unwrap();
        let rows: Vec<(String, String)> = conn
            .prepare("SELECT key, value_json FROM trial_system_attributes ORDER BY trial_id")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(rows, vec![("constraints".into(), "[-1.5,0.25]".into())]);
        let legacy: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM trial_user_attributes WHERE key='atune:constraints'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(legacy, 0);
        assert_eq!(
            super::super::encoding::rdb_datetime(FIXED_MILLIS),
            Some("2021-01-01 00:00:00.000000".into())
        );
        drop(conn);
    }

    /// Requires the same pinned interpreter as the CLI round-trip gate.
    fn pinned_python() -> std::ffi::OsString {
        let python = std::env::var_os("ATUNE_OPTUNA_PYTHON").unwrap_or_else(|| "python3".into());
        let output = Command::new(&python)
            .args(["-c", "import optuna; assert optuna.__version__ == '5.0.0', optuna.__version__; print(optuna.__version__)"])
            .output().expect("run pinned Optuna interpreter");
        assert!(
            output.status.success(),
            "Optuna 5.0.0 required: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "5.0.0");
        python
    }

    #[test]
    #[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
    fn real_optuna_loads_the_export() {
        let (_dir, path) = temp_db("optuna");
        let study = single_objective();
        export_study_rdb(&study, &path).unwrap();

        // The atune-side truth for trial #0, to spot-check Optuna against.
        let view = study.view().unwrap();
        let trial0 = view.all().find(|t| t.number.get() == 0).unwrap();
        let expected_params = external_params(trial0);

        // Load the file with real Optuna and dump what it read back.
        let script = r#"
import optuna, json, sys, os
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
url = "sqlite:///" + os.path.abspath(sys.argv[1])
study = optuna.load_study(study_name="rdb-single", storage=url)
trials = study.get_trials(deepcopy=False)
def value(t):
    try:
        return t.value
    except Exception:
        return None
spot = next(t for t in trials if t.number == 0)
print(json.dumps({
    "version": optuna.__version__,
    "name": study.study_name,
    "directions": [d.name for d in study.directions],
    "n_trials": len(trials),
    "spot_params": spot.params,
    "spot_value": value(spot),
    "spot_state": spot.state.name,
}))
"#;
        let output = Command::new(pinned_python())
            .arg("-c")
            .arg(script)
            .arg(&path)
            .output()
            .expect("run python3");
        assert!(
            output.status.success(),
            "python failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let dump: Value = serde_json::from_slice(&output.stdout).expect("python JSON");
        eprintln!(
            "optuna {} loaded study {} ({} trials)",
            dump["version"], dump["name"], dump["n_trials"]
        );
        assert_eq!(dump["name"], "rdb-single");
        assert_eq!(dump["directions"], serde_json::json!(["MINIMIZE"]));
        assert_eq!(dump["n_trials"], 3);
        assert_eq!(dump["spot_state"], "COMPLETE");
        assert_eq!(dump["spot_value"], 0.42);
        // Every param round-trips through the RDB by external repr (categorical by
        // typed payload, bool as a Python bool, numerics as numbers).
        assert_eq!(dump["spot_params"], expected_params);
    }

    #[test]
    fn nan_objective_degrades_to_fail_and_nan_intermediate_uses_native_variant() {
        // FIX A + FIX B regression guard, read off the emitted rows.
        let (_dir, path) = temp_db("nan");
        export_study_rdb(&nan_study(), &path).unwrap();
        let conn = Connection::open(&path).unwrap();

        // FIX A: the NaN-objective trial (#0) is FAIL with no `trial_values` row.
        let state0: String = conn
            .query_row("SELECT state FROM trials WHERE number = 0", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(state0, "FAIL", "a NaN objective must export as FAIL");
        let value_rows: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM trial_values v JOIN trials t ON t.trial_id = v.trial_id \
                 WHERE t.number = 0",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(value_rows, 0, "a NaN objective writes no trial_values row");
        // The degradation is recorded, not silent: the real state + a flag.
        let original: String = conn
            .query_row(
                "SELECT a.value_json FROM trial_user_attributes a \
                 JOIN trials t ON t.trial_id = a.trial_id \
                 WHERE t.number = 0 AND a.\"key\" = 'atune:original_state'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(original, "\"complete\"");
        let flag: String = conn
            .query_row(
                "SELECT a.value_json FROM trial_user_attributes a \
                 JOIN trials t ON t.trial_id = a.trial_id \
                 WHERE t.number = 0 AND a.\"key\" = 'atune:objective_not_finite'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(flag, "true");

        // FIX B: the NaN intermediate (#1, step 10) uses the native NAN variant
        // with a NULL float column; #1 itself stays COMPLETE (finite objective).
        let (value, value_type): (Option<f64>, String) = conn
            .query_row(
                "SELECT i.intermediate_value, i.intermediate_value_type \
                 FROM trial_intermediate_values i JOIN trials t ON t.trial_id = i.trial_id \
                 WHERE t.number = 1 AND i.step = 10",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(value_type, "NAN");
        assert_eq!(
            value, None,
            "a NaN intermediate stores NULL in the float column"
        );
        let state1: String = conn
            .query_row("SELECT state FROM trials WHERE number = 1", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(state1, "COMPLETE");
    }

    #[test]
    #[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
    fn real_optuna_loads_the_nan_exports() {
        // The true oracle for FIX A + FIX B: before the fix, `get_trials()` on
        // either NaN export raised `AssertionError` and the whole study was
        // unloadable. Now it must succeed, reading the NaN intermediate as `nan`.
        let (_dir, path) = temp_db("optuna_nan");
        export_study_rdb(&nan_study(), &path).unwrap();

        let script = r#"
import optuna, json, sys, os, math
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
url = "sqlite:///" + os.path.abspath(sys.argv[1])
study = optuna.load_study(study_name="rdb-nan", storage=url)
trials = study.get_trials(deepcopy=False)  # raised AssertionError before the fix
by_num = {t.number: t for t in trials}
t0, t1 = by_num[0], by_num[1]
print(json.dumps({
    "n_trials": len(trials),
    "t0_state": t0.state.name,
    "t0_values_is_none": t0.values is None,
    "t0_original_state": t0.user_attrs.get("atune:original_state"),
    "t0_not_finite": t0.user_attrs.get("atune:objective_not_finite"),
    "t1_state": t1.state.name,
    "t1_inter_10_is_nan": math.isnan(t1.intermediate_values[10]),
}))
"#;
        let output = Command::new(pinned_python())
            .arg("-c")
            .arg(script)
            .arg(&path)
            .output()
            .expect("run python3");
        assert!(
            output.status.success(),
            "python failed (an AssertionError means the loader rejected the export): {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let dump: Value = serde_json::from_slice(&output.stdout).expect("python JSON");
        assert_eq!(dump["n_trials"], 2);
        assert_eq!(dump["t0_state"], "FAIL");
        assert_eq!(dump["t0_values_is_none"], true);
        assert_eq!(dump["t0_original_state"], "complete");
        assert_eq!(dump["t0_not_finite"], true);
        assert_eq!(dump["t1_state"], "COMPLETE");
        assert_eq!(
            dump["t1_inter_10_is_nan"], true,
            "the NaN intermediate must read back as nan"
        );
    }

    #[test]
    fn re_export_truncates_and_replaces_an_existing_file() {
        // Exercises the `path.exists()` → `remove_file` truncate branch: a second
        // export to the same path must fully replace the first study, not merge
        // with or fail against it.
        let (_dir, path) = temp_db("reexport");
        export_study_rdb(&single_objective(), &path).unwrap(); // "rdb-single", 3 trials
        assert!(path.exists());
        export_study_rdb(&multi_objective(), &path).unwrap(); // "rdb-multi", 2 trials

        let conn = Connection::open(&path).unwrap();
        // Still a valid Optuna store: the version stamps are present.
        let (schema_version, library_version): (i64, String) = conn
            .query_row(
                "SELECT schema_version, library_version FROM version_info WHERE version_info_id = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(schema_version, 12);
        assert_eq!(library_version, "5.0.0");
        // The second study fully replaced the first (name + trial count).
        let name: String = conn
            .query_row("SELECT study_name FROM studies", [], |row| row.get(0))
            .unwrap();
        assert_eq!(name, "rdb-multi");
        let n_trials: i64 = conn
            .query_row("SELECT COUNT(*) FROM trials", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            n_trials, 2,
            "the re-export replaced the 3-trial study with the 2-trial one"
        );
    }

    /// Every row the RDB export of `optuna_compat`'s conversion fixture writes,
    /// one line per row in table and key order, with each cell's `SQLite` type.
    fn conversion_rows(multi: bool) -> String {
        use rusqlite::types::ValueRef;
        use std::fmt::Write as _;
        let (config, trials) = super::super::super::tests::conversion_fixture(multi);
        let exports: Vec<_> = trials.iter().map(|t| ExportTrial::new(t, None)).collect();
        let (_dir, path) = temp_db(if multi { "pin_multi" } else { "pin_single" });
        write_rdb(&path, &config, &UserAttrs::new(), &exports).unwrap();
        let conn = Connection::open(&path).unwrap();
        let mut out = String::new();
        for table in [
            "studies",
            "study_directions",
            "study_user_attributes",
            "study_system_attributes",
            "trials",
            "trial_params",
            "trial_values",
            "trial_intermediate_values",
            "trial_user_attributes",
            "trial_system_attributes",
            "trial_heartbeats",
        ] {
            let mut stmt = conn
                .prepare(&format!("SELECT * FROM {table} ORDER BY 1"))
                .unwrap();
            let width = stmt.column_count();
            let mut rows = stmt.query([]).unwrap();
            while let Some(row) = rows.next().unwrap() {
                let cells: Vec<String> = (0..width)
                    .map(|index| match row.get_ref(index).unwrap() {
                        ValueRef::Null => "NULL".to_owned(),
                        ValueRef::Integer(value) => format!("i{value}"),
                        ValueRef::Real(value) => format!("r{value:?}"),
                        ValueRef::Text(text) => format!("t{}", String::from_utf8_lossy(text)),
                        ValueRef::Blob(blob) => format!("b{blob:?}"),
                    })
                    .collect();
                writeln!(out, "{table}|{}", cells.join("|")).unwrap();
            }
        }
        out
    }

    #[test]
    fn single_objective_conversions_write_the_same_rows() {
        assert_eq!(
            conversion_rows(false),
            concat!(
                r#"studies|i1|tpin"#,
                "\n",
                r#"study_directions|i1|tMAXIMIZE|i1|i0"#,
                "\n",
                r#"study_user_attributes|i1|i1|tatune:exported_by|t"atune optuna-compat""#,
                "\n",
                r#"study_user_attributes|i2|i1|tatune:seed|t"11""#,
                "\n",
                r#"study_user_attributes|i3|i1|tatune:resource_unit|t"steps""#,
                "\n",
                r#"trials|i1|i0|i1|tCOMPLETE|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.000000"#,
                "\n",
                r#"trials|i2|i1|i1|tPRUNED|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.001000"#,
                "\n",
                r#"trials|i3|i2|i1|tPRUNED|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.002000"#,
                "\n",
                r#"trials|i4|i3|i1|tFAIL|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.003000"#,
                "\n",
                r#"trials|i5|i4|i1|tFAIL|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.004000"#,
                "\n",
                r#"trials|i6|i5|i1|tFAIL|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.005000"#,
                "\n",
                r#"trials|i7|i6|i1|tRUNNING|t2021-01-01 00:00:00.000000|NULL"#,
                "\n",
                r#"trials|i8|i7|i1|tWAITING|t2021-01-01 00:00:00.000000|NULL"#,
                "\n",
                r#"trials|i9|i8|i1|tRUNNING|t2021-01-01 00:00:00.000000|NULL"#,
                "\n",
                r#"trials|i10|i9|i1|tCOMPLETE|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.009000"#,
                "\n",
                r#"trials|i11|i10|i1|tCOMPLETE|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.010000"#,
                "\n",
                r#"trials|i12|i11|i1|tCOMPLETE|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.011000"#,
                "\n",
                r#"trials|i13|i12|i1|tCOMPLETE|NULL|NULL"#,
                "\n",
                r#"trial_params|i1|i1|tlr|r0.001|t{"name":"FloatDistribution","attributes":{"low":0.00001,"high":0.1,"log":true,"step":null}}"#,
                "\n",
                r#"trial_params|i2|i1|tnorm|r1.0|t{"name":"CategoricalDistribution","attributes":{"choices":[false,true]}}"#,
                "\n",
                r#"trial_params|i3|i1|tunits|r128.0|t{"name":"IntDistribution","attributes":{"low":1,"high":512,"log":false,"step":1}}"#,
                "\n",
                r#"trial_params|i4|i1|twidth|r1.0|t{"name":"CategoricalDistribution","attributes":{"choices":[32,0.5,true,"s"]}}"#,
                "\n",
                r#"trial_values|i1|i1|i0|r0.25|tFINITE"#,
                "\n",
                r#"trial_values|i2|i2|i0|r0.7|tFINITE"#,
                "\n",
                r#"trial_values|i3|i3|i0|r0.6|tFINITE"#,
                "\n",
                r#"trial_values|i4|i10|i0|NULL|tINF_NEG"#,
                "\n",
                r#"trial_values|i5|i12|i0|r1.0|tFINITE"#,
                "\n",
                r#"trial_values|i6|i12|i1|r2.0|tFINITE"#,
                "\n",
                r#"trial_values|i7|i12|i2|r3.0|tFINITE"#,
                "\n",
                r#"trial_values|i8|i13|i0|r1.0|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i1|i1|i10|r0.8|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i2|i1|i20|r0.5|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i3|i2|i5|r0.9|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i4|i2|i6|r0.7|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i5|i3|i5|r0.65|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i6|i5|i1|NULL|tNAN"#,
                "\n",
                r#"trial_intermediate_values|i7|i7|i3|NULL|tINF_POS"#,
                "\n",
                r#"trial_intermediate_values|i8|i9|i4|NULL|tINF_NEG"#,
                "\n",
                r#"trial_user_attributes|i1|i1|tatune:trial_id|t"100""#,
                "\n",
                r#"trial_user_attributes|i2|i2|tatune:trial_id|t"101""#,
                "\n",
                r#"trial_user_attributes|i3|i3|tatune:trial_id|t"102""#,
                "\n",
                r#"trial_user_attributes|i4|i4|tatune:trial_id|t"103""#,
                "\n",
                r#"trial_user_attributes|i5|i4|tatune:original_state|t"complete""#,
                "\n",
                r#"trial_user_attributes|i6|i4|tatune:objective_not_finite|ttrue"#,
                "\n",
                r#"trial_user_attributes|i7|i5|tatune:trial_id|t"104""#,
                "\n",
                r#"trial_user_attributes|i8|i5|tatune:original_state|t"pruned""#,
                "\n",
                r#"trial_user_attributes|i9|i5|tatune:objective_not_finite|ttrue"#,
                "\n",
                r#"trial_user_attributes|i10|i6|tatune:trial_id|t"105""#,
                "\n",
                r#"trial_user_attributes|i11|i6|tatune:error|t"boom""#,
                "\n",
                r#"trial_user_attributes|i12|i7|tatune:trial_id|t"106""#,
                "\n",
                r#"trial_user_attributes|i13|i8|tatune:trial_id|t"107""#,
                "\n",
                r#"trial_user_attributes|i14|i9|tatune:trial_id|t"108""#,
                "\n",
                r#"trial_user_attributes|i15|i10|tatune:trial_id|t"109""#,
                "\n",
                r#"trial_user_attributes|i16|i11|tatune:trial_id|t"110""#,
                "\n",
                r#"trial_user_attributes|i17|i12|tatune:trial_id|t"111""#,
                "\n",
                r#"trial_user_attributes|i18|i13|tatune:trial_id|t"112""#,
                "\n",
                r#"trial_system_attributes|i1|i1|tconstraints|t[0.5,-1.0]"#,
                "\n",
            )
        );
    }

    #[test]
    fn multi_objective_conversions_write_the_same_rows() {
        assert_eq!(
            conversion_rows(true),
            concat!(
                r#"studies|i1|tpin"#,
                "\n",
                r#"study_directions|i1|tMINIMIZE|i1|i0"#,
                "\n",
                r#"study_directions|i2|tMAXIMIZE|i1|i1"#,
                "\n",
                r#"study_user_attributes|i1|i1|tatune:exported_by|t"atune optuna-compat""#,
                "\n",
                r#"study_user_attributes|i2|i1|tatune:seed|t"11""#,
                "\n",
                r#"study_user_attributes|i3|i1|tatune:resource_unit|t"steps""#,
                "\n",
                r#"trials|i1|i0|i1|tCOMPLETE|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.000000"#,
                "\n",
                r#"trials|i2|i1|i1|tPRUNED|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.001000"#,
                "\n",
                r#"trials|i3|i2|i1|tPRUNED|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.002000"#,
                "\n",
                r#"trials|i4|i3|i1|tFAIL|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.003000"#,
                "\n",
                r#"trials|i5|i4|i1|tFAIL|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.004000"#,
                "\n",
                r#"trials|i6|i5|i1|tFAIL|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.005000"#,
                "\n",
                r#"trials|i7|i6|i1|tRUNNING|t2021-01-01 00:00:00.000000|NULL"#,
                "\n",
                r#"trials|i8|i7|i1|tWAITING|t2021-01-01 00:00:00.000000|NULL"#,
                "\n",
                r#"trials|i9|i8|i1|tRUNNING|t2021-01-01 00:00:00.000000|NULL"#,
                "\n",
                r#"trials|i10|i9|i1|tCOMPLETE|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.009000"#,
                "\n",
                r#"trials|i11|i10|i1|tCOMPLETE|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.010000"#,
                "\n",
                r#"trials|i12|i11|i1|tCOMPLETE|t2021-01-01 00:00:00.000000|t2021-01-01 00:01:00.011000"#,
                "\n",
                r#"trials|i13|i12|i1|tCOMPLETE|NULL|NULL"#,
                "\n",
                r#"trial_params|i1|i1|tlr|r0.001|t{"name":"FloatDistribution","attributes":{"low":0.00001,"high":0.1,"log":true,"step":null}}"#,
                "\n",
                r#"trial_params|i2|i1|tnorm|r1.0|t{"name":"CategoricalDistribution","attributes":{"choices":[false,true]}}"#,
                "\n",
                r#"trial_params|i3|i1|tunits|r128.0|t{"name":"IntDistribution","attributes":{"low":1,"high":512,"log":false,"step":1}}"#,
                "\n",
                r#"trial_params|i4|i1|twidth|r1.0|t{"name":"CategoricalDistribution","attributes":{"choices":[32,0.5,true,"s"]}}"#,
                "\n",
                r#"trial_values|i1|i1|i0|r0.25|tFINITE"#,
                "\n",
                r#"trial_values|i2|i1|i1|r-0.25|tFINITE"#,
                "\n",
                r#"trial_values|i3|i2|i0|r0.7|tFINITE"#,
                "\n",
                r#"trial_values|i4|i2|i1|r-0.7|tFINITE"#,
                "\n",
                r#"trial_values|i5|i3|i0|r0.6|tFINITE"#,
                "\n",
                r#"trial_values|i6|i3|i1|r-0.6|tFINITE"#,
                "\n",
                r#"trial_values|i7|i10|i0|NULL|tINF_NEG"#,
                "\n",
                r#"trial_values|i8|i10|i1|NULL|tINF_POS"#,
                "\n",
                r#"trial_values|i9|i12|i0|r1.0|tFINITE"#,
                "\n",
                r#"trial_values|i10|i12|i1|r2.0|tFINITE"#,
                "\n",
                r#"trial_values|i11|i12|i2|r3.0|tFINITE"#,
                "\n",
                r#"trial_values|i12|i13|i0|r1.0|tFINITE"#,
                "\n",
                r#"trial_values|i13|i13|i1|r-1.0|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i1|i1|i10|r0.8|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i2|i1|i20|r0.5|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i3|i2|i5|r0.9|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i4|i2|i6|r0.7|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i5|i3|i5|r0.65|tFINITE"#,
                "\n",
                r#"trial_intermediate_values|i6|i5|i1|NULL|tNAN"#,
                "\n",
                r#"trial_intermediate_values|i7|i7|i3|NULL|tINF_POS"#,
                "\n",
                r#"trial_intermediate_values|i8|i9|i4|NULL|tINF_NEG"#,
                "\n",
                r#"trial_user_attributes|i1|i1|tatune:trial_id|t"100""#,
                "\n",
                r#"trial_user_attributes|i2|i2|tatune:trial_id|t"101""#,
                "\n",
                r#"trial_user_attributes|i3|i3|tatune:trial_id|t"102""#,
                "\n",
                r#"trial_user_attributes|i4|i4|tatune:trial_id|t"103""#,
                "\n",
                r#"trial_user_attributes|i5|i4|tatune:original_state|t"complete""#,
                "\n",
                r#"trial_user_attributes|i6|i4|tatune:objective_not_finite|ttrue"#,
                "\n",
                r#"trial_user_attributes|i7|i5|tatune:trial_id|t"104""#,
                "\n",
                r#"trial_user_attributes|i8|i5|tatune:original_state|t"pruned""#,
                "\n",
                r#"trial_user_attributes|i9|i5|tatune:objective_not_finite|ttrue"#,
                "\n",
                r#"trial_user_attributes|i10|i6|tatune:trial_id|t"105""#,
                "\n",
                r#"trial_user_attributes|i11|i6|tatune:error|t"boom""#,
                "\n",
                r#"trial_user_attributes|i12|i7|tatune:trial_id|t"106""#,
                "\n",
                r#"trial_user_attributes|i13|i8|tatune:trial_id|t"107""#,
                "\n",
                r#"trial_user_attributes|i14|i9|tatune:trial_id|t"108""#,
                "\n",
                r#"trial_user_attributes|i15|i10|tatune:trial_id|t"109""#,
                "\n",
                r#"trial_user_attributes|i16|i11|tatune:trial_id|t"110""#,
                "\n",
                r#"trial_user_attributes|i17|i12|tatune:trial_id|t"111""#,
                "\n",
                r#"trial_user_attributes|i18|i13|tatune:trial_id|t"112""#,
                "\n",
                r#"trial_system_attributes|i1|i1|tconstraints|t[0.5,-1.0]"#,
                "\n",
            )
        );
    }
}
