//! Native command-line integration checks for the showcase binary.

use std::process::Command;

#[test]
fn selected_native_run_prints_its_summary_without_stderr() {
    let output = Command::new(env!("CARGO_BIN_EXE_atune_showcase"))
        .args(["--run", "rastrigin/random/none", "--budget", "1"])
        .output()
        .expect("atune_showcase should launch");

    assert!(
        output.status.success(),
        "atune_showcase failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("summary should be UTF-8");
    assert!(
        stdout.contains("run=rastrigin/random/none seed=42 budget=4 trials=4 best="),
        "expected selected run summary, got: {stdout}"
    );
    assert!(
        stdout.contains(" digest="),
        "expected digest in summary: {stdout}"
    );
    assert!(
        output.stderr.is_empty(),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
