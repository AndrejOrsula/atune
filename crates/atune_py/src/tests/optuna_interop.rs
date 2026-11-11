//! `Study.export_optuna_journal`, `Study.export_optuna_rdb` and
//! `atune.import_optuna_journal`: the facade's Optuna converters through the
//! Python binding.

use std::io::Cursor;

use atune_facade::optuna_compat;
use pyo3::conversion::FromPyObjectOwned;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Runs `code` with `globals`, panicking with the Python error if it raises.
fn run_python(py: Python<'_>, globals: &Bound<'_, PyDict>, code: &std::ffi::CStr) {
    py.run(code, Some(globals), None)
        .unwrap_or_else(|error| panic!("python raised:\n{error}"));
}

/// The global `name` that `code` left in `globals`, extracted as `T`.
fn global<'py, T: FromPyObjectOwned<'py>>(globals: &Bound<'py, PyDict>, name: &str) -> T {
    globals
        .get_item(name)
        .ok()
        .flatten()
        .and_then(|value| value.extract().ok())
        .unwrap_or_else(|| panic!("{name} is missing or mistyped"))
}

/// Python's journal export is byte-identical to `atune export --optuna` on the
/// same study (the CLI's read-only reader path), and the RDB export is an
/// `SQLite` database; neither may overwrite the study's own journal.
#[test]
fn exports_match_the_cli_writers_and_refuse_the_study_file() {
    crate::init_python();
    let dir = crate::test_support::TempDir::new("optuna-export");
    let study_path = dir.join("study.atj");
    let journal_path = dir.join("export.log");
    let rdb_path = dir.join("export.db");
    let utf8 = |path: &std::path::Path| path.to_str().unwrap_or_else(|| panic!("utf-8")).to_owned();
    let refused: Vec<String> = Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("study_path", utf8(&study_path)).unwrap();
        globals
            .set_item("journal_path", utf8(&journal_path))
            .unwrap();
        globals.set_item("rdb_path", utf8(&rdb_path)).unwrap();
        run_python(
            py,
            &globals,
            cr#"
import pathlib
import atune
study = atune.create_study(direction="maximize", storage=study_path, seed=5, name="exp")
def objective(trial):
    x = trial.suggest_float("x", -1.0, 1.0)
    width = trial.suggest_categorical("width", [32, 64])
    trial.report(x, 1)
    return x + width
study.optimize(objective, n_trials=4)
assert study.export_optuna_journal(pathlib.Path(journal_path)) is None
assert study.export_optuna_rdb(rdb_path) is None
refused = []
for export in (study.export_optuna_journal, study.export_optuna_rdb):
    try:
        export(study_path)
    except atune.AtuneError as error:
        refused.append(f"{type(error).__name__}: {error}")
del study
"#,
        );
        global(&globals, "refused")
    });
    assert_eq!(refused.len(), 2, "{refused:?}");
    for message in &refused {
        assert!(
            message.starts_with("AtuneError: ") && message.contains("aliases a protected source"),
            "{message}"
        );
    }

    let storage = atune_facade::open_storage_read_only(&utf8(&study_path)).unwrap();
    let reader = atune_facade::StudyReader::try_new_with_storage(storage).unwrap();
    let mut cli = Vec::new();
    optuna_compat::export_reader(&reader, &mut cli).unwrap();
    let python = std::fs::read(&journal_path).unwrap();
    assert_eq!(
        String::from_utf8_lossy(&python),
        String::from_utf8_lossy(&cli)
    );
    assert!(python.windows(4).any(|window| window == b"[32,"));
    let rdb = std::fs::read(&rdb_path).unwrap();
    assert!(rdb.starts_with(b"SQLite format 3\0"));
}

/// The facade import test's deleted-study fixture plus one more surviving
/// trial, and an Optuna sampler-state system attr on both surviving trials:
/// five parsed, two attempted and committed, six skipped entries under five
/// reasons (the system attr's reason counts twice).
fn mixed_journal() -> String {
    let trial = |study_id: usize, value: f64, user_attrs: serde_json::Value| {
        let system_attrs = if study_id == 1 {
            serde_json::json!({"sampler_state": value})
        } else {
            serde_json::json!({})
        };
        let line = serde_json::json!({
            "op_code": 4,
            "study_id": study_id,
            "state": 1,
            "value": value,
            "values": serde_json::Value::Null,
            "distributions": {},
            "params": {},
            "user_attrs": user_attrs,
            "system_attrs": system_attrs,
            "intermediate_values": {},
        });
        format!("{line}\n")
    };
    [
        r#"{"op_code":0,"study_name":"deleted","directions":[1]}"#.to_owned() + "\n",
        trial(0, 1.0, serde_json::json!({"atune:constraints": [0.5]})),
        trial(
            0,
            2.0,
            serde_json::json!({"atune:constraints": [0.25, 0.75]}),
        ),
        trial(
            0,
            3.0,
            serde_json::json!({"atune:constraints": "historical"}),
        ),
        r#"{"op_code":1,"study_id":0}"#.to_owned() + "\n",
        r#"{"op_code":0,"study_name":"surviving","directions":[1]}"#.to_owned() + "\n",
        trial(1, 4.0, serde_json::json!({"atune:constraints": [-1.0]})),
        trial(1, 5.0, serde_json::json!({"atune:constraints": [-2.0]})),
    ]
    .concat()
}

/// The eight `OptunaImportReport` fields, in declaration order.
type Fields = (usize, usize, usize, usize, usize, usize, usize, Vec<String>);

/// Every `OptunaImportReport` field equals the facade report for the same
/// journal, and the imported study is the one `atune import` would build.
#[test]
fn import_report_mirrors_the_facade_report() {
    let text = mixed_journal();
    let expected = optuna_compat::import_journal(
        Cursor::new(text.as_bytes()),
        &atune_facade::MemStorage::new(),
    )
    .unwrap();
    assert_eq!(
        (expected.parsed, expected.attempted, expected.committed),
        (5, 2, 2)
    );
    assert_eq!(
        (expected.incompatible, expected.studies, expected.trials),
        (6, 1, 2)
    );
    assert_eq!(
        (expected.skipped_total(), expected.skipped_notes().len()),
        (6, 5)
    );

    crate::init_python();
    let dir = crate::test_support::TempDir::new("optuna-import");
    let source = dir.join("optuna.log");
    std::fs::write(&source, &text).unwrap();
    let destination = dir.join("imported.atj");
    let (fields, repr, values): (Fields, String, Vec<f64>) = Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("source", &source).unwrap();
        globals.set_item("destination", &destination).unwrap();
        run_python(
            py,
            &globals,
            c"
import atune
report = atune.import_optuna_journal(source, str(destination), max_operations=64)
fields = (report.parsed, report.attempted, report.committed, report.incompatible,
          report.studies, report.trials, report.skipped_total, report.skipped)
text = repr(report)
study = atune.load_study(str(destination))
values = [trial.value for trial in study.trials]
del study
",
        );
        (
            global(&globals, "fields"),
            global(&globals, "text"),
            global(&globals, "values"),
        )
    });
    assert_eq!(
        fields,
        (
            expected.parsed,
            expected.attempted,
            expected.committed,
            expected.incompatible,
            expected.studies,
            expected.trials,
            expected.skipped_total(),
            expected.skipped_notes(),
        )
    );
    assert!(expected.skipped_total() > 0);
    assert_eq!(
        repr,
        format!(
            "<atune.OptunaImportReport studies=1 trials=2 committed=2 skipped={}>",
            expected.skipped_total()
        )
    );
    assert_eq!(values, [4.0, 5.0]);
}

/// Each `max_*` keyword reaches its `ImportOptions` limit: a limit too small
/// for the journal raises naming that resource. An invalid limit and a missing
/// source raise before the destination file is created. All are `AtuneError`.
#[test]
fn import_limits_reach_the_facade_options() {
    crate::init_python();
    let dir = crate::test_support::TempDir::new("optuna-import-limits");
    let source = dir.join("optuna.log");
    std::fs::write(&source, mixed_journal()).unwrap();
    let destination = dir.join("never.atj");
    let messages: Vec<(String, String)> = Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("source", &source).unwrap();
        globals.set_item("destination", &destination).unwrap();
        globals
            .set_item("missing", dir.join("missing.log"))
            .unwrap();
        run_python(
            py,
            &globals,
            cr#"
import atune
messages = []
cases = [
    (source, ":memory:", {"max_source_bytes": 16}),
    (source, ":memory:", {"max_line_bytes": 16}),
    (source, ":memory:", {"max_operations": 2}),
    (source, ":memory:", {"max_model_entries": 1}),
    (source, str(destination), {"max_operations": 0}),
    (missing, str(destination), {}),
]
for path, storage, limits in cases:
    try:
        atune.import_optuna_journal(path, storage, **limits)
    except atune.AtuneError as error:
        messages.append((type(error).__name__, str(error)))
"#,
        );
        global(&globals, "messages")
    });
    let expected = [
        "Optuna import source bytes",
        "Optuna import line bytes",
        "Optuna import operations",
        "Optuna import model entries",
        "Optuna import operations",
        "cannot open the Optuna journal",
    ];
    assert_eq!(messages.len(), expected.len(), "{messages:?}");
    for ((kind, message), resource) in messages.iter().zip(expected) {
        assert_eq!(kind, "AtuneError");
        assert!(message.contains(resource), "{message:?} names {resource:?}");
    }
    assert!(
        !destination.exists(),
        "a refused import must not create the destination"
    );
}

/// `journal_max_records` and `journal_max_bytes` reach a `*.atj`
/// destination as `create_study`'s do. A records or byte cap too small for
/// the batch refuses the whole import, so the destination holds no study until
/// a later import with roomy caps commits it; any other storage spec and a
/// zero cap raise before the destination exists.
#[test]
fn import_journal_caps_reach_a_journal_destination() {
    crate::init_python();
    let dir = crate::test_support::TempDir::new("optuna-import-journal-caps");
    let source = dir.join("optuna.log");
    std::fs::write(&source, mixed_journal()).unwrap();
    let capped = dir.join("capped.atj");
    let db = dir.join("never.db");
    let zero = dir.join("zero.atj");
    Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("source", &source).unwrap();
        globals.set_item("capped", &capped).unwrap();
        globals.set_item("db", &db).unwrap();
        globals.set_item("zero", &zero).unwrap();
        run_python(
            py,
            &globals,
            cr#"
import atune
def refusal(call):
    try:
        call()
    except BaseException as error:
        return (type(error).__name__, str(error))
    return ("accepted", "")
small = [
    refusal(lambda: atune.import_optuna_journal(source, str(capped), journal_max_records=1)),
    refusal(lambda: atune.import_optuna_journal(source, str(capped), journal_max_bytes=64)),
]
empty = refusal(lambda: atune.load_study(str(capped), study_name="surviving"))
report = atune.import_optuna_journal(
    source, str(capped), journal_max_records=1_000_000, journal_max_bytes=1 << 20
)
committed = report.committed
trials = len(atune.load_study(str(capped), study_name="surviving").trials)
other = [
    refusal(lambda: atune.import_optuna_journal(source, ":memory:", journal_max_records=4)),
    refusal(lambda: atune.import_optuna_journal(source, str(db), journal_max_bytes=4096)),
]
zero_cap = refusal(lambda: atune.import_optuna_journal(source, str(zero), journal_max_records=0))
"#,
        );
        let small: Vec<(String, String)> = global(&globals, "small");
        assert_eq!(small.len(), 2);
        for ((kind, message), resource) in small.iter().zip(["journal records", "journal bytes"]) {
            assert_eq!(kind, "AtuneError", "{message}");
            assert!(message.contains(resource), "{message:?} names {resource:?}");
        }
        let (kind, message): (String, String) = global(&globals, "empty");
        assert_eq!(kind, "AtuneError", "{message}");
        assert!(
            message.contains("no study"),
            "a refused batch leaves no study: {message}"
        );
        let committed: usize = global(&globals, "committed");
        let trials: usize = global(&globals, "trials");
        assert!(committed > 0);
        assert_eq!(
            committed, trials,
            "the roomy import committed every trial once"
        );
        let other: Vec<(String, String)> = global(&globals, "other");
        for (kind, message) in &other {
            assert_eq!(kind, "AtuneError", "{message}");
            assert!(message.contains("is not one"), "{message}");
        }
        let (kind, _): (String, String) = global(&globals, "zero_cap");
        assert_eq!(kind, "ValueError", "a zero cap is refused");
    });
    assert!(
        !db.exists(),
        "a refused spec must not create the SQLite file"
    );
    assert!(!zero.exists(), "a zero cap must not create the journal");
}

/// The exports are live `Study` operations: from a thread other than the
/// one that created the study they raise and write nothing.
#[test]
fn exports_are_bound_to_the_owner_thread() {
    crate::init_python();
    let dir = crate::test_support::TempDir::new("optuna-export-thread");
    let target = dir.join("export.out");
    let messages: Vec<String> = Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("target", &target).unwrap();
        run_python(
            py,
            &globals,
            cr#"
import threading
import atune
study = atune.create_study(seed=1)
study.optimize(lambda t: t.suggest_float("x", 0.0, 1.0), n_trials=1)
messages = []
def foreign():
    for export in (study.export_optuna_journal, study.export_optuna_rdb):
        try:
            export(target)
        except atune.AtuneError as error:
            messages.append(str(error))
worker = threading.Thread(target=foreign)
worker.start()
worker.join()
del study
"#,
        );
        global(&globals, "messages")
    });
    assert_eq!(messages.len(), 2, "{messages:?}");
    for message in &messages {
        assert!(message.contains("belongs to another thread"), "{message}");
    }
    assert!(!target.exists());
}
