//! Caller-visible CLI behavior for the multi-objective suite.

use serde_json::{Value, json};
use std::fs;
use std::process::Command;

#[test]
fn cli_arguments_shape_report_and_cell_progress() {
    let output_dir = tempfile::tempdir().expect("temporary output directory");
    let report_path = output_dir.path().join("report.json");
    let output = Command::new(env!("CARGO_BIN_EXE_atune-mo-suite"))
        .args([
            "--problems",
            "zdt1:2",
            "--arms",
            "random",
            "--evaluations",
            "8",
            "--seeds",
            "40,2",
            "--population",
            "4",
            "--jobs",
            "1",
            "--out",
        ])
        .arg(&report_path)
        .output()
        .expect("run atune-mo-suite");

    assert!(
        output.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("stdout is UTF-8");
    assert!(stdout.lines().any(|line| {
        line == "atune multi-objective suite: problems=1, samplers=1, seeds=2 (40..41), evaluations=8, population=4, jobs=1"
    }));

    assert!(stdout.lines().any(|line| line.split_whitespace().eq([
        "sampler",
        "median",
        "hypervolume",
        "wide",
        "hypervolume",
        "convergence",
        "IGD"
    ])));

    let stderr = String::from_utf8(output.stderr).expect("stderr is UTF-8");
    let progress: Vec<&str> = stderr.lines().collect();
    assert_eq!(progress.len(), 2, "unexpected progress output: {stderr}");
    assert!(progress[0].starts_with("[1/2 "), "{}", progress[0]);
    assert!(progress[1].starts_with("[2/2 "), "{}", progress[1]);
    assert!(progress[0].contains("s] zdt1-2d random seed 40: hv "));
    assert!(progress[1].contains("s] zdt1-2d random seed 41: hv "));

    let report_text = fs::read_to_string(report_path).expect("report was written");
    let report: Value = serde_json::from_str(&report_text).expect("report is valid JSON");
    assert_eq!(
        report["config"],
        json!({
            "problems": ["zdt1-2d"],
            "arms": ["random"],
            "evaluations": 8,
            "seed_start": 40,
            "seed_count": 2,
            "population": 4,
            "jobs": 1,
        })
    );
    assert_eq!(report["cells"].as_array().map(Vec::len), Some(2));
}
