#![expect(clippy::expect_used, reason = "integration assertions")]
//! Byte-level proof that plain CLI fields cannot inject terminal controls.
//!
//! The commands below deliberately use a parameter name containing an ANSI
//! sequence. Human output must contain the literal `\\u{hex}` spelling, while
//! JSON, journals, and the shell handshake retain their existing contracts.

use assert_cmd::Command;
use atune::id::StudyId;
use atune::space::{Distribution, ParamValue};
use atune::storage::{Cursor, JournalStorage, ParamWrite, Storage};
use atune::study::StudyConfig;
use atune::trial::TrialState;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::{fs, str};
use tempfile::TempDir;

const CONTROL: &str = "\u{1b}[31mred";
const ESCAPED_CONTROL: &str = r"\u{1b}[31mred";
const OSC_CONTROL: &str = "\u{1b}]8;;https://example.invalid\u{7}osc";
const ESCAPED_OSC_CONTROL: &str = r"\u{1b}]8;;https://example.invalid\u{7}osc";

fn atune() -> Command {
    Command::cargo_bin("atune").expect("the atune binary is built by the test harness")
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Writes one complete trial with a deliberately hostile parameter name.
fn write_trial(storage: &JournalStorage, study: StudyId, value: f64, objective: f64) {
    let record = storage.create_trial(study, None).expect("create trial");
    assert!(
        storage
            .try_transition(record.id, TrialState::Waiting, TrialState::Running)
            .expect("start trial")
    );
    storage
        .write_params(
            record.id,
            &[
                ParamWrite {
                    name: CONTROL.to_owned(),
                    distribution: Distribution::try_new_with_float(0.0, 100.0)
                        .expect("distribution"),
                    value: ParamValue::F64(value),
                },
                ParamWrite {
                    name: "optimizer".to_owned(),
                    distribution: Distribution::try_new_with_categorical_labels([
                        CONTROL,
                        OSC_CONTROL,
                        "safe",
                    ])
                    .expect("categorical distribution"),
                    value: ParamValue::Cat(1),
                },
            ],
        )
        .expect("write parameter");
    storage
        .set_values(record.id, &[objective])
        .expect("write objective");
    assert!(
        storage
            .try_transition(record.id, TrialState::Running, TrialState::Complete)
            .expect("finish trial")
    );
}

/// The top four trials press the upper bound, making `doctor` emit a finding.
fn pressed_study(path: &Path) {
    let storage = JournalStorage::try_new(path).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("plain-output"))
        .expect("create study");
    for i in 0..16_u32 {
        let value = if i < 4 { 99.0 } else { 50.0 };
        write_trial(&storage, study, value, f64::from(i));
    }
}

fn assert_no_raw_escape(bytes: &[u8], context: &str) {
    assert!(
        !bytes.contains(&0x1b),
        "{context} contains a raw ESC byte: {bytes:?}"
    );
}

#[test]
fn best_run_importance_and_doctor_escape_dynamic_plain_fields() {
    let dir = TempDir::new().expect("tempdir");
    let study = dir.path().join("pressed.atj");
    pressed_study(&study);

    let best = atune()
        .args(["best", "--study"])
        .arg(&study)
        .output()
        .expect("run best");
    assert!(best.status.success(), "best failed: {:?}", best.stderr);
    assert_no_raw_escape(&best.stdout, "best stdout");
    let best_text = String::from_utf8(best.stdout).expect("best is utf8");
    assert!(
        best_text.contains(ESCAPED_CONTROL),
        "best text: {best_text}"
    );
    assert!(
        best_text.contains(ESCAPED_OSC_CONTROL),
        "best OSC value: {best_text}"
    );

    let importance = atune()
        .args(["importance", "--study"])
        .arg(&study)
        .output()
        .expect("run importance");
    assert!(
        importance.status.success(),
        "importance failed: {:?}",
        importance.stderr
    );
    assert_no_raw_escape(&importance.stdout, "importance stdout");
    let importance_text = String::from_utf8(importance.stdout).expect("importance is utf8");
    assert!(
        importance_text.contains(ESCAPED_CONTROL),
        "importance text: {importance_text}"
    );

    let doctor = atune()
        .args(["doctor", "--sampler", "random", "--study"])
        .arg(&study)
        .output()
        .expect("run doctor");
    assert_eq!(
        doctor.status.code(),
        Some(3),
        "doctor stderr: {:?}",
        doctor.stderr
    );
    assert_no_raw_escape(&doctor.stdout, "doctor stdout");
    let doctor_text = String::from_utf8(doctor.stdout).expect("doctor is utf8");
    assert!(
        doctor_text.contains(&format!("! {ESCAPED_CONTROL}")),
        "doctor text: {doctor_text}"
    );

    let run_study = dir.path().join("run.atj");
    let run_name = "run\u{1b}[32mname";
    let param = format!("{CONTROL}=uniform(0,1)");
    let run = atune()
        .args(["run", "--study"])
        .arg(&run_study)
        .args([
            "--name",
            run_name,
            "--trials",
            "1",
            "--sampler",
            "random",
            "--param",
        ])
        .arg(param)
        .args(["--", "/usr/bin/printf", "1"])
        .output()
        .expect("run one trial");
    assert!(run.status.success(), "run failed: {:?}", run.stderr);
    assert_no_raw_escape(&run.stdout, "run stdout");
    let run_text = String::from_utf8(run.stdout).expect("run is utf8");
    assert!(
        run_text.contains(r"run\u{1b}[32mname"),
        "run banner: {run_text}"
    );
    assert!(run_text.contains(ESCAPED_CONTROL), "run config: {run_text}");

    let import_input = dir.path().join(format!("input-{CONTROL}.journal"));
    fs::copy(fixture("optuna_single_v1.journal"), &import_input).expect("copy Optuna fixture");
    let import_storage = dir.path().join(format!("imported-{CONTROL}.atj"));
    let import = atune()
        .arg("import")
        .arg(&import_input)
        .args(["--storage"])
        .arg(&import_storage)
        .output()
        .expect("run import");
    assert!(
        import.status.success(),
        "import failed: {:?}",
        import.stderr
    );
    assert_no_raw_escape(&import.stdout, "import stdout");
    let import_text = String::from_utf8(import.stdout).expect("import is utf8");
    assert!(
        import_text.contains(ESCAPED_CONTROL),
        "import paths: {import_text}"
    );
}

#[test]
fn machine_outputs_and_shell_handshake_keep_their_existing_contracts() {
    let dir = TempDir::new().expect("tempdir");
    let study = dir.path().join("machine.atj");
    pressed_study(&study);

    let json = atune()
        .args(["best", "--format", "json", "--study"])
        .arg(&study)
        .output()
        .expect("run best json");
    assert!(json.status.success(), "best json failed: {:?}", json.stderr);
    let parsed: Value = serde_json::from_slice(&json.stdout).expect("best json parses");
    assert_eq!(parsed["params"][CONTROL], 99.0);
    assert_eq!(parsed["params"]["optimizer"], OSC_CONTROL);
    assert_no_raw_escape(&json.stdout, "json stdout");

    let replayed = JournalStorage::try_new_read_only(&study).expect("replay committed journal");
    let trials = replayed
        .sync(StudyId::new(0), Cursor::BEGIN)
        .expect("read persisted parameters")
        .deltas;
    assert!(
        trials
            .iter()
            .any(|delta| delta.trial.params.get(CONTROL).is_some()),
        "journal preserves the original parameter name"
    );

    let ask_study = dir.path().join("ask.atj");
    let ask = atune()
        .args(["ask", "--study"])
        .arg(&ask_study)
        .args([CONTROL, "uniform(0,1)"])
        .output()
        .expect("run ask");
    assert!(ask.status.success(), "ask failed: {:?}", ask.stderr);
    assert_no_raw_escape(&ask.stdout, "ask stdout");
    assert!(!ask.stdout.is_empty(), "ask must return a value");
    assert!(
        str::from_utf8(&ask.stdout)
            .expect("ask is utf8")
            .trim()
            .parse::<f64>()
            .is_ok(),
        "ask stdout is a bare numeric protocol value: {:?}",
        ask.stdout
    );
}

#[test]
fn final_errors_and_clap_diagnostics_have_no_raw_escape() {
    let dir = TempDir::new().expect("tempdir");
    let missing = dir.path().join(format!("missing-{CONTROL}.atj"));
    let error = atune()
        .args(["best", "--study"])
        .arg(&missing)
        .output()
        .expect("run missing study");
    assert_eq!(error.status.code(), Some(2));
    assert_no_raw_escape(&error.stderr, "runtime error stderr");
    assert!(
        String::from_utf8_lossy(&error.stderr).contains(ESCAPED_CONTROL),
        "escaped path missing: {:?}",
        error.stderr
    );

    let invalid = atune()
        .arg(format!("invalid{CONTROL}"))
        .output()
        .expect("run invalid clap command");
    assert_eq!(invalid.status.code(), Some(2));
    assert_no_raw_escape(&invalid.stdout, "clap stdout");
    assert_no_raw_escape(&invalid.stderr, "clap stderr");
}

/// Unicode bidirectional controls reorder how a terminal displays the text
/// around them, so a parameter name holding one could make `best` show a
/// different name or value than the study holds. Each is escaped like
/// any other control.
#[test]
fn best_escapes_bidirectional_controls_in_plain_fields() {
    const BIDI: &str = "\u{202a}\u{202b}\u{202c}\u{202d}\u{202e}\u{2066}\u{2067}\u{2068}\u{2069}\u{200e}\u{200f}\u{61c}x";
    const ESCAPED_BIDI: &str = r"\u{202a}\u{202b}\u{202c}\u{202d}\u{202e}\u{2066}\u{2067}\u{2068}\u{2069}\u{200e}\u{200f}\u{61c}x";

    let dir = TempDir::new().expect("tempdir");
    let study = dir.path().join("bidi.atj");
    let ask = atune()
        .args(["ask", "--study"])
        .arg(&study)
        .args([BIDI, "uniform(0,1)"])
        .output()
        .expect("run ask");
    assert!(ask.status.success(), "ask failed: {:?}", ask.stderr);
    let tell = atune()
        .args(["tell", "--study"])
        .arg(&study)
        .arg("1")
        .output()
        .expect("run tell");
    assert!(tell.status.success(), "tell failed: {:?}", tell.stderr);

    let best = atune()
        .args(["best", "--study"])
        .arg(&study)
        .output()
        .expect("run best");
    assert!(best.status.success(), "best failed: {:?}", best.stderr);
    let text = String::from_utf8(best.stdout).expect("best is utf8");
    assert!(
        text.contains(&format!("  {ESCAPED_BIDI} = ")),
        "best text: {text:?}"
    );
    assert!(
        !text
            .chars()
            .any(|character| character != 'x' && BIDI.contains(character)),
        "best text holds a raw bidi control: {text:?}"
    );
}
