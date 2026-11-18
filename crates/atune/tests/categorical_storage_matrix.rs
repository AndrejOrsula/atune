//! Categorical schemas and values round-trip through each storage backend.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "integration tests use direct assertions for backend failures"
)]

use atune_core::id::{StudyId, TrialId};
use atune_core::space::{
    CatChoiceValue, CatChoices, Distribution, ParamSpec, ParamValue, SpaceSchema,
};
use atune_core::storage::{Cursor, MemStorage, ParamWrite, Storage};
use atune_core::study::StudyConfig;
use atune_core::trial::FrozenTrial;

const PARAMETER: &str = "choice";

fn mixed_choices() -> CatChoices {
    CatChoices::try_new_with_typed_choices([
        ("bool-choice", CatChoiceValue::Bool(true)),
        ("i64-choice", CatChoiceValue::I64(-9)),
        (
            "finite-f64-choice",
            CatChoiceValue::F64(f64::from_bits(0x3fd5_5555_5555_5555)),
        ),
        (
            "numeric-looking-string",
            CatChoiceValue::String("1".to_owned()),
        ),
        (
            "boolean-looking-string",
            CatChoiceValue::String("true".to_owned()),
        ),
    ])
    .expect("mixed categorical choices are valid")
}

struct MatrixFixture {
    config: StudyConfig,
    choices: CatChoices,
    study: StudyId,
    trials: Vec<TrialId>,
}

fn populate(storage: &dyn Storage, name: &str) -> MatrixFixture {
    let choices = mixed_choices();
    let distribution = Distribution::new_with_categorical_choices(choices.clone());
    let space =
        SpaceSchema::try_new([ParamSpec::try_new(PARAMETER, distribution.clone()).unwrap()])
            .expect("categorical schema is valid");
    let config = StudyConfig::new(name).with_space(space);
    let study = storage
        .create_study(config.clone())
        .expect("create categorical study");

    let mut trials = Vec::with_capacity(choices.len());
    for index in 0..choices.len() {
        let trial = storage
            .create_trial(study, None)
            .expect("create categorical trial");
        let index = u32::try_from(index).expect("fixture index fits in u32");
        storage
            .write_params(
                trial.id,
                &[ParamWrite {
                    name: PARAMETER.to_owned(),
                    distribution: distribution.clone(),
                    value: ParamValue::Cat(index),
                }],
            )
            .expect("write categorical parameter");
        trials.push(trial.id);
    }

    MatrixFixture {
        config,
        choices,
        study,
        trials,
    }
}

fn assert_trial(frozen: &FrozenTrial, choices: &CatChoices, index: u32) {
    assert_eq!(frozen.params.get(PARAMETER), Some(&ParamValue::Cat(index)));
    match frozen.distributions.get(PARAMETER) {
        Some(Distribution::Cat { choices: actual }) => {
            assert_eq!(actual, choices);
            assert_eq!(actual.value(index), choices.value(index));
        }
        other => panic!("categorical distribution was not preserved: {other:?}"),
    }
}

fn assert_matrix(storage: &dyn Storage, fixture: &MatrixFixture) {
    assert_eq!(storage.study_config(fixture.study).unwrap(), fixture.config);

    for (index, trial) in fixture.trials.iter().copied().enumerate() {
        let index = u32::try_from(index).unwrap();
        let frozen = storage.get_trial(trial).unwrap();
        assert_trial(&frozen, &fixture.choices, index);
    }

    let page = storage.sync(fixture.study, Cursor::BEGIN).unwrap();
    for (index, trial) in fixture.trials.iter().copied().enumerate() {
        let index = u32::try_from(index).unwrap();
        let delta = page
            .deltas
            .iter()
            .find(|delta| delta.trial.id == trial)
            .unwrap_or_else(|| panic!("sync omitted categorical trial {trial}"));
        assert_trial(&delta.trial, &fixture.choices, index);
    }
}

#[test]
fn mixed_categorical_values_round_trip_through_mem_storage() {
    let storage = MemStorage::new();
    let fixture = populate(&storage, "categorical-mem");
    assert_matrix(&storage, &fixture);
}

#[cfg(any(feature = "system", feature = "sqlite"))]
mod temp_support {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::{env, fs, process};

    #[derive(Debug)]
    pub(super) struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        pub(super) fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let serial = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "atune-p0-categorical-{tag}-{}-{serial}",
                process::id()
            ));
            fs::create_dir(&path).expect("create categorical test temp dir");
            Self { path }
        }

        pub(super) fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(feature = "system")]
#[test]
fn mixed_categorical_values_round_trip_through_journal_reopen() {
    use atune::storage::JournalStorage;
    use temp_support::TempDir;

    let temp = TempDir::new("journal");
    let path = temp.path().join("categorical.atj");
    let fixture = {
        let storage = JournalStorage::try_new(&path).unwrap();
        let fixture = populate(&storage, "categorical-journal");
        assert_matrix(&storage, &fixture);
        fixture
    };

    let reopened = JournalStorage::try_new(&path).unwrap();
    assert_matrix(&reopened, &fixture);
}

#[cfg(feature = "sqlite")]
#[test]
fn mixed_categorical_values_round_trip_through_sqlite_reopen() {
    use atune::storage::SqliteStorage;
    use temp_support::TempDir;

    let temp = TempDir::new("sqlite");
    let path = temp.path().join("categorical.db");
    let fixture = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let fixture = populate(&storage, "categorical-sqlite");
        assert_matrix(&storage, &fixture);
        fixture
    };

    let reopened = SqliteStorage::try_new(&path).unwrap();
    assert_matrix(&reopened, &fixture);
}

#[cfg(feature = "remote")]
#[test]
fn mixed_categorical_values_round_trip_through_remote_private_wire() {
    use atune::storage::RemoteStorage;
    use std::sync::Arc;

    let storage = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
    let fixture = populate(&storage, "categorical-remote");
    assert_matrix(&storage, &fixture);
}

const LEGACY_CHOICES_FIXTURE: &str = r#"["true","1","0.5"]"#;
const LEGACY_DISTRIBUTION_FIXTURE: &str = r#"{"Cat":{"choices":["true","1","0.5"]}}"#;

#[test]
fn legacy_untagged_string_fixture_remains_storage_compatible() {
    let choices: CatChoices = serde_json::from_str(LEGACY_CHOICES_FIXTURE).unwrap();
    assert_eq!(
        choices.value(0),
        Some(&CatChoiceValue::String("true".to_owned()))
    );
    assert_eq!(
        choices.value(1),
        Some(&CatChoiceValue::String("1".to_owned()))
    );
    assert_eq!(
        choices.value(2),
        Some(&CatChoiceValue::String("0.5".to_owned()))
    );

    let distribution: Distribution = serde_json::from_str(LEGACY_DISTRIBUTION_FIXTURE).unwrap();
    assert_eq!(
        distribution,
        Distribution::new_with_categorical_choices(choices)
    );

    let storage = MemStorage::new();
    let space =
        SpaceSchema::try_new([ParamSpec::try_new(PARAMETER, distribution.clone()).unwrap()])
            .unwrap();
    let study = storage
        .create_study(StudyConfig::new("legacy-categorical").with_space(space))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage
        .write_params(
            trial.id,
            &[ParamWrite {
                name: PARAMETER.to_owned(),
                distribution: distribution.clone(),
                value: ParamValue::Cat(1),
            }],
        )
        .unwrap();
    let frozen = storage.get_trial(trial.id).unwrap();
    assert_eq!(frozen.params.get(PARAMETER), Some(&ParamValue::Cat(1)));
    assert_eq!(frozen.distributions.get(PARAMETER), Some(&distribution));
}

#[test]
fn categorical_schema_rejects_duplicates_non_finite_values_and_unknown_versions() {
    let duplicate = CatChoices::try_new_with_typed_choices([
        ("same", CatChoiceValue::Bool(true)),
        ("same", CatChoiceValue::I64(1)),
    ])
    .unwrap_err();
    assert!(duplicate.to_string().contains("duplicate"), "{duplicate}");

    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error =
            CatChoices::try_new_with_typed_choices([("non-finite", CatChoiceValue::F64(value))])
                .unwrap_err();
        assert!(error.to_string().contains("non-finite"), "{error}");
    }

    let unknown_version = r#"{
        "version": 99,
        "choices": [{"label":"a","value":{"type":"string","value":"a"}}]
    }"#;
    let error = serde_json::from_str::<CatChoices>(unknown_version).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("incompatible categorical choice schema version"),
        "{error}"
    );
}

#[cfg(feature = "remote")]
#[test]
fn remote_unknown_wire_version_fails_loud() {
    use atune::storage::RemoteStorage;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut hello = String::new();
        reader.read_line(&mut hello).unwrap();
        assert!(
            hello.contains("atune_wire"),
            "unexpected client hello: {hello}"
        );

        let mut writer = stream;
        writer
            .write_all(
                br#"{"atune_wire":99,"accepted":false}
"#,
            )
            .unwrap();
        writer.flush().unwrap();
    });

    let error = RemoteStorage::try_new(address).unwrap_err();
    assert!(
        error.to_string().contains("wire version mismatch"),
        "{error}"
    );
    server.join().unwrap();
}
