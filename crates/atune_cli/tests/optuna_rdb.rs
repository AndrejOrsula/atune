//! Fidelity tests for `atune export --optuna-rdb` (the Optuna RDB-sqlite writer).
//!
//! The CLI always builds with the `atune` crate's `optuna-rdb` feature on (see
//! `atune_cli/Cargo.toml`), so — like `optuna_export.rs` — this file is *not*
//! cfg-gated; it always runs. The exhaustive schema/value assertions live as unit
//! tests inside `atune`'s `optuna_compat::rdb` module (they need `rusqlite` to
//! read the file back); this file guards the **CLI wiring**:
//!
//! - `atune export --study <atj> --optuna-rdb <db>` exits 0 and writes a real
//!   sqlite file carrying Optuna's version stamps (checked on the raw bytes, so
//!   the assertion needs neither `rusqlite` nor Python);
//! - `--optuna` and `--optuna-rdb` compose (each names its own output), and
//!   `--optuna-rdb` alone writes nothing to stdout;
//! - a gated real-Optuna load (`python3 -c import optuna`) opens the database and
//!   reads the study back — the true fidelity oracle, skipped cleanly when Optuna
//!   is absent.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::panic
)]

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use atune::space::Scale;
use atune::storage::JournalStorage;
use atune::study::{Direction, Study, StudyConfig};

const STUDY_NAME: &str = "rdb-cli";

/// Builds a small single-objective study in `path`: a complete trial with all
/// four distribution kinds and an intermediate curve, a pruned trial, and a
/// failed trial. Drops the write handle on return so the CLI can open it.
fn populate(path: &Path) {
    let storage = Arc::new(JournalStorage::open(path).unwrap());
    let cfg = StudyConfig::new(STUDY_NAME)
        .with_seed(7)
        .with_directions([Direction::Minimize])
        .unwrap();
    let study = Study::builder().storage(storage).create(cfg).unwrap();

    // #0 complete, every kind, an intermediate curve.
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
    let _ = ctx.suggest_cat("opt", &["adam", "sgd"]).unwrap();
    let _ = ctx.suggest_bool("norm").unwrap();
    ctx.report(10, &[0.8]).unwrap();
    ctx.report(20, &[0.5]).unwrap();
    study.tell(ctx, 0.42.into()).unwrap();

    // #1 pruned (value = last intermediate).
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    ctx.report(10, &[0.9]).unwrap();
    ctx.report(20, &[0.55]).unwrap();
    study.tell_pruned(ctx).unwrap();

    // #2 failed.
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    study.tell_failed(ctx, "diverged").unwrap();
}

/// `true` if `haystack` contains the byte sequence `needle`.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// Asserts `bytes` are an sqlite file stamped as an Optuna 4.9.0 RDB store.
fn assert_optuna_sqlite(bytes: &[u8]) {
    assert!(
        bytes.starts_with(b"SQLite format 3\0"),
        "not an sqlite database (bad header magic)"
    );
    // The version stamps are stored as TEXT and appear verbatim in the file.
    assert!(
        contains(bytes, b"v3.2.0.a"),
        "missing alembic_version stamp"
    );
    assert!(contains(bytes, b"4.9.0"), "missing library_version stamp");
}

#[test]
fn cli_writes_a_valid_optuna_rdb_file() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    let db = dir.path().join("out.db");
    populate(&atj);

    let output = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["export", "--study"])
        .arg(&atj)
        .arg("--optuna-rdb")
        .arg(&db)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // `--optuna-rdb` alone emits nothing to stdout (no journal dump).
    assert!(
        output.stdout.is_empty(),
        "stdout should be empty for --optuna-rdb only"
    );
    assert!(db.exists(), "the database file was not written");
    assert_optuna_sqlite(&std::fs::read(&db).unwrap());
}

#[test]
fn cli_can_write_both_journal_and_rdb() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    let journal = dir.path().join("out.optuna.log");
    let db = dir.path().join("out.db");
    populate(&atj);

    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["export", "--study"])
        .arg(&atj)
        .arg("--optuna")
        .arg(&journal)
        .arg("--optuna-rdb")
        .arg(&db)
        .assert()
        .success();

    // Both outputs exist and are the right shape.
    let journal_text = std::fs::read_to_string(&journal).unwrap();
    assert!(
        journal_text
            .lines()
            .next()
            .unwrap()
            .contains("\"op_code\":0"),
        "journal should open with CREATE_STUDY"
    );
    assert_optuna_sqlite(&std::fs::read(&db).unwrap());
}

#[test]
fn cli_export_of_missing_study_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("nope.atj");
    let db = dir.path().join("out.db");
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["export", "--study"])
        .arg(&atj)
        .arg("--optuna-rdb")
        .arg(&db)
        .assert()
        .failure()
        .code(2);
    assert!(
        !db.exists(),
        "a failed export must not leave a database behind"
    );
}

/// `true` if `python3 -c "import optuna"` succeeds — the round-trip gate.
fn optuna_importable() -> bool {
    Command::new("python3")
        .args(["-c", "import optuna"])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

#[test]
fn real_optuna_loads_the_cli_export() {
    if !optuna_importable() {
        eprintln!("skipping optuna rdb round-trip: `python3 -c import optuna` failed");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    let db = dir.path().join("out.db");
    populate(&atj);

    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["export", "--study"])
        .arg(&atj)
        .arg("--optuna-rdb")
        .arg(&db)
        .assert()
        .success();

    let script = r#"
import optuna, json, sys, os
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
url = "sqlite:///" + os.path.abspath(sys.argv[1])
study = optuna.load_study(study_name=sys.argv[2], storage=url)
trials = study.get_trials(deepcopy=False)
print(json.dumps({
    "version": optuna.__version__,
    "name": study.study_name,
    "directions": [d.name for d in study.directions],
    "n_trials": len(trials),
    "states": [t.state.name for t in trials],
}))
"#;
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(&db)
        .arg(STUDY_NAME)
        .output()
        .expect("run python3");
    assert!(
        output.status.success(),
        "python failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let dump: serde_json::Value = serde_json::from_slice(&output.stdout).expect("python JSON");
    eprintln!(
        "optuna {} loaded {} ({} trials)",
        dump["version"], dump["name"], dump["n_trials"]
    );
    assert_eq!(dump["name"], STUDY_NAME);
    assert_eq!(dump["directions"], serde_json::json!(["MINIMIZE"]));
    assert_eq!(dump["n_trials"], 3);
    assert_eq!(
        dump["states"],
        serde_json::json!(["COMPLETE", "PRUNED", "FAIL"])
    );
}
