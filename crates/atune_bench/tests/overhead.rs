//! Executable storage-count, artifact, and cleanup coverage for the overhead arm.
#![cfg(feature = "overhead")]

use serde_json::Value;
use std::collections::BTreeSet;
use std::process::Command;

#[test]
fn tiny_storage_arm_reaches_counts_and_removes_files() {
    let directory = tempfile::tempdir().unwrap();
    let scratch = directory.path().join("scratch");
    std::fs::create_dir(&scratch).unwrap();
    let out = directory.path().join("out.json");
    let output = Command::new(env!("CARGO_BIN_EXE_atune-overhead"))
        .args([
            "--trials",
            "20,60",
            "--backends",
            "mem,journal,sqlite",
            "--seed",
            "7",
            "--repeats",
            "2",
            "--out",
        ])
        .arg(&out)
        .env("TMPDIR", &scratch)
        .env("TMP", &scratch)
        .env("TEMP", &scratch)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(report["schema"], "atune.overhead");
    assert_eq!(report["version"], 1);
    assert_eq!(report["protocol"], "random-ask-suggest-tell-zero-v1");
    assert_eq!(report["cleanup_completed"], true);
    assert!(report["identity"]["os"].is_string());
    let rows = report["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 12);
    let mut combinations = BTreeSet::new();
    for row in rows {
        assert_eq!(row["arm"], "atune");
        assert_eq!(row["tool_version"], env!("CARGO_PKG_VERSION"));
        let count = row["trials"].as_u64().unwrap();
        assert!([20, 60].contains(&count));
        assert_eq!(row["stored_trials"], count);
        assert_eq!(row["completed_trials"], count);
        assert_eq!(row["window"], count);
        let repeat = row["repeat"].as_u64().unwrap();
        assert!(repeat < 2);
        assert_eq!(row["seed"], 7 + repeat);
        let backend = row["backend"].as_str().unwrap();
        assert!(["mem", "journal", "sqlite"].contains(&backend));
        assert!(combinations.insert((backend, count, repeat)));
        let q1 = row["q1_ns"].as_f64().unwrap();
        let q3 = row["q3_ns"].as_f64().unwrap();
        let median = row["median_ns"].as_f64().unwrap();
        assert!(q1 > 0.0, "q1 {q1} is positive");
        assert!(q1 <= median, "q1 {q1} is at most the median {median}");
        assert!(median <= q3, "the median {median} is at most q3 {q3}");
        // The binary writes exactly `q3 - q1`.
        assert_eq!(
            row["iqr_ns"].as_f64().unwrap().to_bits(),
            (q3 - q1).to_bits()
        );
        assert!(row["total_wall_ns"].as_f64().unwrap() >= q3);
    }
    assert_eq!(String::from_utf8_lossy(&output.stdout).lines().count(), 13);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
}

#[test]
fn tiny_tpe_scale_arm_times_the_last_window_of_each_count() {
    let directory = tempfile::tempdir().unwrap();
    let out = directory.path().join("tpe.json");
    let output = Command::new(env!("CARGO_BIN_EXE_atune-overhead"))
        .args([
            "--trials",
            "50,200",
            "--backends",
            "mem",
            "--sampler",
            "tpe",
            "--seed",
            "11",
            "--out",
        ])
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(report["schema"], "atune.overhead");
    assert_eq!(report["protocol"], "tpe-ask-suggest-tell-square-v1");
    let rows = report["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for (row, (count, window)) in rows.iter().zip([(50, 50), (200, 100)]) {
        assert_eq!(row["backend"], "mem");
        assert_eq!(row["trials"], count);
        assert_eq!(row["completed_trials"], count);
        assert_eq!(row["window"], window);
        let median = row["median_ns"].as_f64().unwrap();
        assert!(median > 0.0 && row["q1_ns"].as_f64().unwrap() <= median);
    }
    assert_eq!(String::from_utf8_lossy(&output.stdout).lines().count(), 3);
}

#[test]
fn invalid_cli_never_writes_an_artifact() {
    let directory = tempfile::tempdir().unwrap();
    let out = directory.path().join("out.json");
    for args in [
        vec!["--trials", "0"],
        vec!["--trials", "20,20"],
        vec!["--trials", "20", "--repeats", "0"],
        vec!["--trials", "20", "--backends", "missing"],
        vec!["--trials", "20", "--backends", "mem,mem"],
        vec!["--trials", "20", "--seed", "4294967295", "--repeats", "2"],
        vec!["--trials", "20", "--trials", "60"],
        vec!["--trials", "20", "--sampler", "cmaes"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_atune-overhead"))
            .args(args)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert_ne!(output.stderr, [] as [u8; 0]);
        assert!(!out.exists());
    }
}
