#![expect(clippy::unwrap_used, reason = "integration assertions")]
//! Output publication must never overwrite a study or its storage sidecars.

use std::path::Path;
use std::sync::Arc;

#[cfg(target_os = "linux")]
use assert_cmd::cargo;
use atune::sqlite::SqliteStorage;
use atune::storage::{JournalStorage, Storage};
use atune::study::{Study, StudyConfig};
use std::fs;
#[cfg(target_os = "linux")]
use std::fs::OpenOptions;
#[cfg(unix)]
use std::os::unix;
#[cfg(target_os = "linux")]
use std::process::Command;

fn populate(path: &Path) {
    let storage: Arc<dyn Storage> = if path.extension().is_some_and(|ext| ext == "db") {
        Arc::new(SqliteStorage::try_new(path).unwrap())
    } else {
        Arc::new(JournalStorage::try_new(path).unwrap())
    };
    let study = Study::builder()
        .storage(storage)
        .create(StudyConfig::new("output-safety"))
        .unwrap();
    let ctx = study.ask().unwrap().unwrap();
    study.tell(ctx, 1.0.into()).unwrap();
}

fn rejected(source: &Path, output: &Path, command: &str, flag: &str) {
    let before = fs::read(source).unwrap();
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .arg(command)
        .arg("--study")
        .arg(source)
        .arg(flag)
        .arg(output)
        .assert()
        .failure();
    assert_eq!(
        fs::read(source).unwrap(),
        before,
        "source changed on rejection"
    );
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .arg("best")
        .arg("--study")
        .arg(source)
        .assert()
        .success();
}

#[test]
fn source_and_hardlink_outputs_are_rejected() {
    for extension in ["atj", "db"] {
        for (command, flag) in [
            ("report", "--out"),
            ("export", "--optuna"),
            ("export", "--optuna-rdb"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let source = dir.path().join(format!("study.{extension}"));
            populate(&source);
            rejected(&source, &source, command, flag);
            let alias = dir.path().join("alias");
            fs::hard_link(&source, &alias).unwrap();
            rejected(&source, &alias, command, flag);
        }
    }
}

#[test]
fn fixed_storage_sidecars_are_protected_even_when_absent() {
    for (extension, suffixes) in [
        ("atj", &[".lock", ".snapshot"][..]),
        ("db", &["-wal", "-shm", "-journal"][..]),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join(format!("study.{extension}"));
        populate(&source);
        for suffix in suffixes {
            let output = dir.path().join(format!("study.{extension}{suffix}"));
            rejected(&source, &output, "report", "--out");
        }
    }
}

#[test]
fn colliding_export_outputs_fail_before_either_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("study.atj");
    let output = dir.path().join("export");
    populate(&source);
    fs::write(&output, b"keep existing output").unwrap();
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .arg("export")
        .arg("--study")
        .arg(&source)
        .arg("--optuna")
        .arg(&output)
        .arg("--optuna-rdb")
        .arg(&output)
        .assert()
        .failure();
    assert_eq!(fs::read(&output).unwrap(), b"keep existing output");
}

#[cfg(unix)]
#[test]
fn symlink_outputs_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("study.atj");
    let alias = dir.path().join("alias");
    populate(&source);
    unix::fs::symlink(&source, &alias).unwrap();
    rejected(&source, &alias, "report", "--out");
}

#[test]
fn relative_and_normalized_source_aliases_are_rejected() {
    for extension in ["atj", "db"] {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join(format!("study.{extension}"));
        populate(&source);
        fs::create_dir(dir.path().join("nested")).unwrap();
        let before = fs::read(&source).unwrap();
        for (command, flag) in [
            ("report", "--out"),
            ("export", "--optuna"),
            ("export", "--optuna-rdb"),
        ] {
            assert_cmd::Command::cargo_bin("atune")
                .unwrap()
                .current_dir(dir.path())
                .arg(command)
                .arg("--study")
                .arg(format!("study.{extension}"))
                .arg(flag)
                .arg(format!("nested/../study.{extension}"))
                .assert()
                .failure();
            assert_eq!(fs::read(&source).unwrap(), before);
        }
    }
}

#[cfg(unix)]
#[test]
fn aliased_parent_cannot_hide_a_source_output_collision() {
    let dir = tempfile::tempdir().unwrap();
    let actual = dir.path().join("actual");
    let alias = dir.path().join("alias");
    fs::create_dir(&actual).unwrap();
    unix::fs::symlink(&actual, &alias).unwrap();
    for extension in ["atj", "db"] {
        let source = actual.join(format!("study.{extension}"));
        populate(&source);
        for (command, flag) in [
            ("report", "--out"),
            ("export", "--optuna"),
            ("export", "--optuna-rdb"),
        ] {
            rejected(
                &source,
                &alias.join(format!("study.{extension}")),
                command,
                flag,
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn journal_write_failure_reports_already_published_rdb() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("study.atj");
    let rdb = dir.path().join("export.db");
    populate(&source);
    let before = fs::read(&source).unwrap();
    // The Linux full device deterministically rejects the journal's stdout
    // write after the independent RDB artifact has been published.
    let full = OpenOptions::new().write(true).open("/dev/full").unwrap();
    let output = Command::new(cargo::cargo_bin("atune"))
        .arg("export")
        .arg("--study")
        .arg(&source)
        .arg("--optuna")
        .arg("-")
        .arg("--optuna-rdb")
        .arg(&rdb)
        .stdout(full)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(fs::metadata(&rdb).unwrap().len() > 0);
    assert_eq!(fs::read(&source).unwrap(), before);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("already published"), "{stderr}");
    assert!(stderr.contains("journal output failed"), "{stderr}");
}
