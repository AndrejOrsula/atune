//! Creating, reopening and concurrently creating studies through the storage catalog.

use pyo3::prelude::{PyAnyMethods, Python};

use super::support;
use crate::study_factory;
use atune_facade::atune_core::scheduler::ScriptedSchedulerCapability;
use atune_facade::atune_core::study::{StudyCreateOutcome, StudyLoadOutcome};
use atune_facade::storage::{JournalStorage, Storage};
use atune_facade::{MemStorage, StudyConfig};
use std::thread;

/// 25. A second `create_study` on a storage that already holds one
///     **raises**, rather than silently starting a second study whose trials
///     renumber from 0.
///
/// This BITES: before the fix both calls could succeed, so a user following
/// Optuna's own resume idiom (rerun the script, same storage, same name) got a
/// fresh study that looked like a resume until they counted the trials. The
/// assertion is on the **error**; there is deliberately no second study to
/// assert anything about.
#[test]
fn a_second_create_study_on_a_non_empty_storage_raises() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"second_create",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    return x * x

# A real journal file, because ":memory:" opens a *fresh* empty backend on every
# call and so can never be non-empty from a second call's point of view — which
# is exactly why every other test in this file is unaffected by the fix.
tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "dbl.atj")

first = atune.create_study(direction="minimize", storage=path, name="same", seed=0)
first.optimize(objective, n_trials=3)
n_first = len(first.trials)

kind = ""
message = ""
try:
    atune.create_study(direction="minimize", storage=path, name="same", seed=0)
    kind = "accepted"
except atune.AtuneError as error:
    kind = "atune-error"
    message = str(error)
except BaseException as error:
    kind = "other:" + type(error).__name__

# The first study is untouched by the refusal.
n_after = len(first.trials)

# And the same for the SQLite backend, exercising the storage catalog through
# the same binding path rather than relying on backend-specific identity.
db = os.path.join(tmp.name, "dbl.db")
first_db = atune.create_study(direction="minimize", storage=db, seed=0)
first_db.optimize(objective, n_trials=2)
db_kind = ""
try:
    atune.create_study(direction="minimize", storage=db, seed=0)
    db_kind = "accepted"
except atune.AtuneError:
    db_kind = "atune-error"
except BaseException as error:
    db_kind = "other:" + type(error).__name__
"#,
        );
        let n_first: usize = module.getattr("n_first").unwrap().extract().unwrap();
        let n_after: usize = module.getattr("n_after").unwrap().extract().unwrap();
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        assert_eq!(n_first, 3, "the first study runs normally");
        assert_eq!(
            kind, "atune-error",
            "a second create_study must raise AtuneError, got {kind:?}"
        );
        assert!(
            message.contains("already holds a study"),
            "the message must say the storage is taken, got {message:?}"
        );
        // The message names the two ways out, so the assertions
        // are on those: a refusal that does not say what to do instead is how a
        // loud error becomes a support question.
        assert!(
            message.contains("atune.load_study"),
            "the message must name load_study, got {message:?}"
        );
        assert!(
            message.contains("load_if_exists=True"),
            "the message must name load_if_exists=True, got {message:?}"
        );
        assert_eq!(n_after, 3, "the refusal leaves the first study untouched");
        let db_kind: String = module.getattr("db_kind").unwrap().extract().unwrap();
        assert_eq!(
            db_kind, "atune-error",
            "the SQLite backend must refuse a second create_study too, got {db_kind:?}"
        );
    });
}

/// 28. `load_study` reopens the one study a journal file holds: the
///     trial numbering **continues** instead of restarting, and the loaded handle
///     runs more trials into the same study.
///
/// This BITES: without `load_study` the binding had no way to reopen a study at
/// all (`create_study` only creates, and refuses a second one), so a
/// Python user could not resume a run — the gap that kept
/// `examples/python/resume.py` from existing.
#[test]
fn load_study_continues_a_journal_backed_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"load_journal",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    return x * x

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "resume.atj")

first = atune.create_study(direction="minimize", storage=path, name="resume", seed=42)
first.optimize(objective, n_trials=5)
n_first = len(first.trials)
first_numbers = [trial.number for trial in first.trials]
# Drop the creating handle: the reopen must depend on the file, not on it.
del first

loaded = atune.load_study(path)
n_loaded = len(loaded.trials)
loaded.optimize(objective, n_trials=4)
numbers = [trial.number for trial in loaded.trials]
n_total = len(numbers)
best_number = loaded.best_trial.number
"#,
        );
        let n_first: usize = module.getattr("n_first").unwrap().extract().unwrap();
        let n_loaded: usize = module.getattr("n_loaded").unwrap().extract().unwrap();
        let numbers: Vec<u64> = module.getattr("numbers").unwrap().extract().unwrap();
        let first_numbers: Vec<u64> = module.getattr("first_numbers").unwrap().extract().unwrap();
        let n_total: usize = module.getattr("n_total").unwrap().extract().unwrap();
        assert_eq!(n_first, 5, "the first handle ran five trials");
        assert_eq!(first_numbers, [0, 1, 2, 3, 4]);
        assert_eq!(
            n_loaded, 5,
            "the loaded handle sees the five trials already in the file"
        );
        assert_eq!(n_total, 9, "four more trials, in the same study");
        assert_eq!(
            numbers,
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            "the numbering continued rather than restarting from 0"
        );
        let best: u64 = module.getattr("best_number").unwrap().extract().unwrap();
        assert!(best < 9, "the best trial is one of the nine");
    });
}

/// 29. The same round trip against a `*.db` `SQLite` file, proving
///     loading uses the storage catalog rather than a backend-specific id.
#[test]
fn load_study_continues_a_sqlite_backed_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"load_sqlite",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    return x * x

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "resume.db")

first = atune.create_study(direction="minimize", storage=path, name="resume", seed=42)
first.optimize(objective, n_trials=3)
del first

loaded = atune.load_study(path, name="resume")
n_before = len(loaded.trials)
loaded.optimize(objective, n_trials=2)
numbers = [trial.number for trial in loaded.trials]
"#,
        );
        let n_before: usize = module.getattr("n_before").unwrap().extract().unwrap();
        let numbers: Vec<u64> = module.getattr("numbers").unwrap().extract().unwrap();
        assert_eq!(n_before, 3, "the SQLite study is found and its trials read");
        assert_eq!(
            numbers,
            [0, 1, 2, 3, 4],
            "trial numbering continues in the SQLite study too"
        );
    });
}

/// 30. `load_study(name=...)` **verifies** the stored name and quotes
///     both names when it disagrees.
///
/// The name is resolved through the storage catalog, then checked against the
/// stored study configuration so mismatches remain explicit and actionable.
#[test]
fn load_study_verifies_the_requested_name() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"load_name_check",
            cr#"
import os
import tempfile
import atune

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "named.atj")
atune.create_study(direction="minimize", storage=path, name="stored", seed=0)

kind = ""
message = ""
try:
    atune.load_study(path, name="wanted")
    kind = "accepted"
except atune.AtuneError as error:
    kind = "atune-error"
    message = str(error)
except BaseException as error:
    kind = "other:" + type(error).__name__

# The matching name, and no name at all, both load.
matched = atune.load_study(path, name="stored") is not None
unnamed = atune.load_study(path) is not None
"#,
        );
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        assert_eq!(
            kind, "atune-error",
            "a name mismatch must raise, got {kind:?}"
        );
        assert!(
            message.contains("\"stored\"") && message.contains("\"wanted\""),
            "the message must quote both names, got {message:?}"
        );
        assert!(
            module
                .getattr("matched")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            module
                .getattr("unnamed")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );

        // Atomic catalog creation bypasses `StudyBuilder::create`, so the
        // binding itself must persist the scheduler marker that another
        // process (notably CLI ask/tell) uses to reject ambiguous composition.
        let path: String = module.getattr("path").unwrap().extract().unwrap();
        let storage = JournalStorage::try_new(path).unwrap();
        let id = match atune_facade::atune_core::study::StudyLocator::new(&storage)
            .load_only()
            .unwrap()
        {
            StudyLoadOutcome::Loaded(id) => id,
            outcome => panic!("Python-created study must be uniquely locatable: {outcome:?}"),
        };
        let config = Storage::study_config(&storage, id).unwrap();
        assert_eq!(
            config.scheduler_capability(),
            Some(ScriptedSchedulerCapability::Nop)
        );
    });
}

/// 31. `load_study` on a storage that holds no study raises the
///     "no study yet" error — including `":memory:"`, which is always empty on
///     open.
///
/// The wording follows `atune_cli`'s own `no_study_yet`, so the CLI and the
/// binding say the same thing about the same situation. `":memory:"` is the
/// interesting case: it opens a *fresh* backend on every call, so a
/// `load_study(":memory:")` can never find anything and must say so rather than
/// hand back an empty study that silently starts from zero.
#[test]
fn load_study_on_an_empty_storage_says_there_is_no_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"load_empty",
            cr#"
import os
import tempfile
import atune

def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

tmp = tempfile.TemporaryDirectory()
missing = os.path.join(tmp.name, "absent.atj")

in_memory = outcome(lambda: atune.load_study(":memory:"))
absent = outcome(lambda: atune.load_study(missing))
"#,
        );
        for name in ["in_memory", "absent"] {
            let observed: String = module.getattr(name).unwrap().extract().unwrap();
            assert!(
                observed.starts_with("atune-error:"),
                "{name} must raise AtuneError, got {observed:?}"
            );
            assert!(
                observed.contains("no study in"),
                "{name}'s message must say there is no study yet, got {observed:?}"
            );
            assert!(
                observed.contains("create_study"),
                "{name}'s message must say what to do instead, got {observed:?}"
            );
        }
    });
}

/// 32. `create_study(load_if_exists=True)` loads the study that is
///     already there — and still verifies its name.
///
/// This is the Optuna resume idiom: rerun the same script against the same
/// storage. Without the keyword the second run raises (test 25), which is loud but
/// still not a resume.
#[test]
fn create_study_load_if_exists_reopens_instead_of_raising() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"load_if_exists",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    return x * x

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "idem.atj")

def run_segment():
    study = atune.create_study(direction="minimize", storage=path, name="idem",
                               seed=7, load_if_exists=True)
    study.optimize(objective, n_trials=3)
    return len(study.trials)

first = run_segment()
second = run_segment()

# The name is still checked on the load path.
kind = ""
try:
    atune.create_study(direction="minimize", storage=path, name="other",
                       seed=7, load_if_exists=True)
    kind = "accepted"
except atune.AtuneError:
    kind = "atune-error"
except BaseException as error:
    kind = "other:" + type(error).__name__
"#,
        );
        let first: usize = module.getattr("first").unwrap().extract().unwrap();
        let second: usize = module.getattr("second").unwrap().extract().unwrap();
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        assert_eq!(first, 3, "the first run creates the study");
        assert_eq!(
            second, 6,
            "the second run loads it and continues, rather than restarting or raising"
        );
        assert_eq!(
            kind, "atune-error",
            "load_if_exists must still verify the name, got {kind:?}"
        );
    });
}

/// Reopening with `load_if_exists=True` checks an explicitly requested space
/// against the one already persisted, while accepting an identical space.
#[test]
fn create_study_load_if_exists_checks_the_declared_search_space() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"load_if_exists_space",
            cr#"
import os
import tempfile
import atune

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "space.atj")
space = {"x": {"kind": "float", "low": 0.0, "high": 1.0}}
different_space = {"x": {"kind": "float", "low": -1.0, "high": 1.0}}

created = atune.create_study(storage=path, search_space=space, name="space")
reopened = atune.create_study(storage=path, search_space=space, name="space",
                              load_if_exists=True)
same_name = reopened.name

kind = "accepted"
message = ""
try:
    atune.create_study(storage=path, search_space=different_space, name="space",
                       load_if_exists=True)
except atune.AtuneError as error:
    kind = "atune-error"
    message = str(error)
except BaseException as error:
    kind = "other:" + type(error).__name__
"#,
        );
        let same_name: String = module.getattr("same_name").unwrap().extract().unwrap();
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        assert_eq!(same_name, "space", "the same declared space reopens");
        assert_eq!(kind, "atune-error", "a different declared space is refused");
        assert!(
            message.contains("search_space must match the stored study search_space"),
            "the mismatch identifies the incompatible setting: {message:?}"
        );
    });
}

/// Concurrent Python callers racing on one durable storage have exactly one
/// creator. The catalog operation is the binding's identity boundary; a
/// check-then-create implementation can let both callers pass the empty check.
#[test]
fn concurrent_create_has_one_winner() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"concurrent_create",
            cr#"
import os
import tempfile
import threading
import atune

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "race.atj")
barrier = threading.Barrier(2)
results = []

def create():
    barrier.wait()
    try:
        atune.create_study(storage=path, name="race", seed=3)
        results.append("created")
    except atune.AtuneError as error:
        results.append(str(error))

threads = [threading.Thread(target=create) for _ in range(2)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()

n_created = results.count("created")
n_occupied = sum("already holds a study" in result for result in results)
"#,
        );
        let n_created: usize = module.getattr("n_created").unwrap().extract().unwrap();
        let n_occupied: usize = module.getattr("n_occupied").unwrap().extract().unwrap();
        assert_eq!(n_created, 1, "exactly one caller may create: {module:?}");
        assert_eq!(
            n_occupied, 1,
            "the losing caller must observe Occupied: {module:?}"
        );
    });
}

/// The exact private operation used by `create_study` has one winner when two
/// binding callers race on the same shared catalog.
#[test]
fn binding_catalog_create_is_atomic_across_threads() {
    use std::sync::{Arc, Barrier};

    let storage = Arc::new(MemStorage::new());
    let barrier = Arc::new(Barrier::new(2));
    let results = thread::scope(|scope| {
        let first_storage = Arc::clone(&storage);
        let first_barrier = Arc::clone(&barrier);
        let first = scope.spawn(move || {
            first_barrier.wait();
            study_factory::create_if_empty(first_storage.as_ref(), StudyConfig::new("race"))
        });
        let second_storage = Arc::clone(&storage);
        let second_barrier = Arc::clone(&barrier);
        let second = scope.spawn(move || {
            second_barrier.wait();
            study_factory::create_if_empty(second_storage.as_ref(), StudyConfig::new("race"))
        });
        [first.join().unwrap(), second.join().unwrap()]
    });
    let created = results
        .iter()
        .filter(|result| matches!(result, Ok(StudyCreateOutcome::Created(_))))
        .count();
    let occupied = results
        .iter()
        .filter(|result| matches!(result, Ok(StudyCreateOutcome::Occupied)))
        .count();
    assert_eq!(
        created, 1,
        "exactly one catalog caller creates: {results:?}"
    );
    assert_eq!(
        occupied, 1,
        "the other catalog caller observes Occupied: {results:?}"
    );
}

/// `create_study` and `load_study` take a `*.atj` journal's caps: the
/// writer stops at its record cap, a reopen under caps the journal is past
/// raises, raised caps reopen it, and a cap on any other spec raises before
/// anything is opened.
#[test]
fn journal_caps_reach_create_and_load_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"journal_caps",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)

def message(call):
    try:
        call()
        return "accepted"
    except atune.AtuneError as error:
        return str(error)

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "capped.atj")

# A records cap now compacts; a byte cap whose half cannot hold the
# compacted state still stops the writer.
study = atune.create_study(storage=path, journal_max_bytes=4096)
capped = message(lambda: study.optimize(objective, n_trials=12))
del study

written = len(atune.load_study(path).trials)
small_records = message(lambda: atune.load_study(path, journal_max_records=2))
small_bytes = message(lambda: atune.load_study(path, journal_max_bytes=64))
raised = len(atune.load_study(path, journal_max_bytes=8192).trials)

db = os.path.join(tmp.name, "study.db")
other = [
    message(lambda: atune.create_study(storage=db, journal_max_records=4)),
    message(lambda: atune.create_study(journal_max_bytes=4096)),
    message(lambda: atune.load_study(db, journal_max_records=4)),
]
db_exists = os.path.exists(db)

zero = "accepted"
try:
    atune.create_study(storage=os.path.join(tmp.name, "zero.atj"), journal_max_records=0)
except BaseException as error:
    zero = type(error).__name__
"#,
        );
        let get = |name: &str| -> String { module.getattr(name).unwrap().extract().unwrap() };
        let capped = get("capped");
        assert!(capped.contains("journal bytes"), "{capped}");
        let written: usize = module.getattr("written").unwrap().extract().unwrap();
        assert!(
            (1..12).contains(&written),
            "the cap stopped the run after {written} trial(s)"
        );
        let small_records = get("small_records");
        assert!(small_records.contains("journal records"), "{small_records}");
        let small_bytes = get("small_bytes");
        assert!(small_bytes.contains("journal bytes"), "{small_bytes}");
        let raised: usize = module.getattr("raised").unwrap().extract().unwrap();
        assert_eq!(raised, written);
        let other: Vec<String> = module.getattr("other").unwrap().extract().unwrap();
        assert_eq!(other.len(), 3);
        for refusal in &other {
            assert!(refusal.contains("is not one"), "{refusal}");
        }
        let db_exists: bool = module.getattr("db_exists").unwrap().extract().unwrap();
        assert!(!db_exists, "no refusal created the SQLite file");
        assert_eq!(get("zero"), "ValueError", "a zero cap is refused");
    });
}
