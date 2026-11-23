//! Optuna import tests.
use super::input::{self, JSON_MAX_FRAMES, JsonEntryScanner, JsonScanError};
use super::{
    DEFAULT_IMPORT_MAX_LINE_BYTES, DEFAULT_IMPORT_MAX_MODEL_ENTRIES, DEFAULT_IMPORT_MAX_OPERATIONS,
    DEFAULT_IMPORT_MAX_SOURCE_BYTES, ImportOptions, ImportReport,
};
use crate::optuna_compat;
use crate::optuna_compat::ExportTrial;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::pareto::TrialConstraints;
use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    AbandonRequest, AtomicImportStorage, ClaimRequest, Cursor as StorageCursor, FailStaleRequest,
    FencedMutation, FencedMutationRequest, FinalizationIntent, ImportBatch, ImportBatchResult,
    ImportOutcome as BatchOutcome, ImportStudy, ImportTrial, ImportTrialOutcome, LeaseObservation,
    MemStorage, OutboxAdvanceRequest, OutboxKey, OutboxPhase, ParamWrite, RenewRequest,
    ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage, StudyCatalog, SyncPage,
    TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
#[cfg(feature = "system")]
use atune_core::storage::{JournalStorage, TerminalOutcome};
use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyReader};
use atune_core::trial::{FrozenTrial, Intermediate, TrialRecord, TrialState, TrialTemplate};
use atune_core::{UserAttrs, pareto, seed_protocol, storage as import_batch};
use serde_json::Value as JsonValue;
use std::borrow::Cow;
#[cfg(feature = "system")]
use std::fs;
use std::io::{self, BufRead, Cursor, Read};
#[cfg(feature = "optuna-rdb")]
use std::result;
use std::str;
use std::sync::{Arc, Mutex};

/// Imports a journal string into a fresh `MemStorage`, returning it plus the
/// report.
fn import(text: &str) -> (MemStorage, ImportReport) {
    let storage = MemStorage::new();
    let report = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();
    (storage, report)
}

/// `0,1,...,count-1` as a JSON array body, to pad a journal line with
/// model entries.
fn integer_list(count: usize) -> String {
    (0..count)
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Imports `line` as a one-line journal whose source and line limits are
/// exactly its size, with one operation and `model_entries` entries allowed,
/// and checks the one study it creates.
fn assert_single_line_import<R: BufRead>(
    line: &str,
    model_entries: usize,
    expected_name: &str,
    reader: R,
) -> ImportReport {
    let text = format!("{line}\n");
    let options = bounded_options(text.len(), line.len(), 1, model_entries);
    let storage = MemStorage::new();
    let report = super::import_journal_with_options(reader, &storage, options).unwrap();

    assert_eq!(report.studies, 1);
    assert_eq!(storage.study_count().unwrap(), 1);
    let studies = storage.list_studies().unwrap();
    assert_eq!(studies.len(), 1);
    assert_eq!(studies[0].name, expected_name);
    report
}

/// [`assert_single_line_import`] reading `line` and its newline in one piece.
fn assert_whole_line_import(line: &str, model_entries: usize, expected_name: &str) {
    let text = format!("{line}\n");
    assert_single_line_import(
        line,
        model_entries,
        expected_name,
        Cursor::new(text.as_bytes()),
    );
}

fn bounded_options(
    source_bytes: usize,
    line_bytes: usize,
    operations: usize,
    model_entries: usize,
) -> ImportOptions {
    ImportOptions::new()
        .max_source_bytes(source_bytes)
        .max_line_bytes(line_bytes)
        .max_operations(operations)
        .max_model_entries(model_entries)
}

fn nested_arrays(depth: usize) -> String {
    format!("{}0{}", "[".repeat(depth), "]".repeat(depth))
}

fn interpreter_batch(trials: Vec<ImportTrial>) -> ImportBatch {
    ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("interpreter-cleanup"),
            user_attrs: UserAttrs::new(),
        }],
        trials,
    }
}

fn interpreter_trial(
    params: Vec<ParamWrite>,
    intermediates: Vec<Intermediate>,
    constraints: Option<Vec<f64>>,
    outcome: BatchOutcome,
) -> ImportTrial {
    ImportTrial {
        study: 0,
        params,
        intermediates,
        user_attrs: UserAttrs::new(),
        constraints,
        outcome,
    }
}

/// A refused import left the destination as it was: no study, no trial and no
/// constraint state.
fn assert_destination_untouched(storage: &MemStorage) {
    assert_eq!(storage.study_count().unwrap(), 0);
    assert_eq!(storage.trial_count().unwrap(), 0);
    assert_eq!(
        storage
            .get_state(&pareto::constraint_scope(StudyId::new(0), TrialId::new(0)))
            .unwrap(),
        None
    );
}

#[test]
fn import_defaults_are_finite_and_documented() {
    let options = ImportOptions::default();
    assert_eq!(DEFAULT_IMPORT_MAX_SOURCE_BYTES, 64 * 1024 * 1024);
    assert_eq!(DEFAULT_IMPORT_MAX_LINE_BYTES, 64 * 1024 * 1024);
    assert_eq!(DEFAULT_IMPORT_MAX_OPERATIONS, 1_048_576);
    assert_eq!(DEFAULT_IMPORT_MAX_MODEL_ENTRIES, 1_048_576);
    options
        .validate()
        .expect("default import options must be valid");
    let _ = ImportOptions::new()
        .max_source_bytes(0)
        .validate()
        .expect_err("zero source byte limit must be rejected");
    let _ = ImportOptions::new()
        .max_line_bytes(usize::MAX)
        .validate()
        .expect_err("unbounded line byte limit must be rejected");
}

#[test]
fn exact_line_and_source_boundaries_import() {
    // Source and line limits equal the bytes read: both bounds are inclusive.
    assert_whole_line_import(
        r#"{"op_code":0,"study_name":"exact","directions":[1]}"#,
        8,
        "exact",
    );
}

#[test]
fn exact_line_boundary_survives_fragmented_reads_and_retains_imported_study() {
    let line = r#"{"op_code":0,"study_name":"fragmented-exact","directions":[1]}"#;
    let text = format!("{line}\n");
    let report = assert_single_line_import(
        line,
        6,
        "fragmented-exact",
        io::BufReader::with_capacity(1, Cursor::new(text.as_bytes())),
    );
    assert_eq!(report.trials, 0);

    let oversized = format!("{line} ");
    let storage = MemStorage::new();
    assert_resource_limit_rejected(
        io::BufReader::with_capacity(1, Cursor::new(oversized.as_bytes())),
        &storage,
        bounded_options(oversized.len(), line.len(), 1, 6),
        super::importer::IMPORT_LINE_BYTES_RESOURCE,
    );
}

#[test]
fn tied_source_and_line_overrun_reports_the_line_limit() {
    let line = r#"{"op_code":0,"study_name":"tie","directions":[1]}"#;
    let storage = MemStorage::new();
    let error = super::import_journal_with_options(
        Cursor::new(line.as_bytes()),
        &storage,
        bounded_options(line.len(), line.len() - 1, 1, 6),
    )
    .unwrap_err();

    assert!(matches!(error, Error::ResourceLimit { resource, .. }
        if resource == super::importer::IMPORT_LINE_BYTES_RESOURCE));
    assert_destination_untouched(&storage);
}

fn assert_limit_error_consumes_bytes(
    text: &[u8],
    source_bytes: usize,
    line_bytes: usize,
    expected_position: u64,
    expected_resource: &str,
) {
    let mut reader = Cursor::new(text);
    let error = super::import_journal_with_options(
        &mut reader,
        &MemStorage::new(),
        bounded_options(source_bytes, line_bytes, 1, 6),
    )
    .unwrap_err();

    assert!(
        matches!(error, Error::ResourceLimit { resource, .. } if resource == expected_resource)
    );
    assert_eq!(reader.position(), expected_position);
}

#[test]
fn source_limit_error_consumes_only_the_overrun_byte() {
    assert_limit_error_consumes_bytes(
        b"ab",
        1,
        1,
        2,
        super::importer::IMPORT_SOURCE_BYTES_RESOURCE,
    );
}

#[test]
fn line_limit_error_consumes_through_the_overrun_byte() {
    assert_limit_error_consumes_bytes(b"ab", 2, 1, 2, super::importer::IMPORT_LINE_BYTES_RESOURCE);
}

/// Imports `text` under a model-entry limit alone.
fn import_with_model_entries(text: &str, model_entries: usize) -> Result<ImportReport> {
    super::import_journal_with_options(
        Cursor::new(text.as_bytes()),
        &MemStorage::new(),
        ImportOptions::new().max_model_entries(model_entries),
    )
}

/// Imports `line` as a one-line journal under exact source and line limits,
/// one operation and eight model entries, and checks the model-entry limit
/// refuses it before anything reaches the destination.
fn assert_line_entry_limit_rejected(line: &str) {
    let text = format!("{line}\n");
    let storage = MemStorage::new();
    assert_resource_limit_rejected(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), line.len(), 1, 8),
        super::importer::IMPORT_MODEL_ENTRIES_RESOURCE,
    );
}

/// Rejects a journal for the named resource limit and verifies that import
/// leaves the destination without published studies, trials, or constraint state.
fn assert_resource_limit_rejected<R: BufRead>(
    reader: R,
    storage: &MemStorage,
    options: ImportOptions,
    expected_resource: &str,
) {
    let error = super::import_journal_with_options(reader, storage, options).unwrap_err();
    assert!(matches!(error, Error::ResourceLimit { resource, .. }
        if resource == expected_resource));
    assert_destination_untouched(storage);
}

#[test]
fn each_retained_operation_kind_is_charged_to_the_model_entry_limit() {
    // Padding studies s1 to s10 retain 20 entries, more than any one line's
    // preflight needs, so the smallest limit is set by the retained entries.
    let study = (0..=10).fold(String::new(), |mut text, index| {
        use std::fmt::Write as _;
        let _ = writeln!(
            text,
            "{{\"op_code\":0,\"study_name\":\"s{index}\",\"directions\":[1]}}"
        );
        text
    });
    let study = study.as_str();
    let trial = concat!(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#, "\n");
    let param = |name: &str| {
        let line = serde_json::json!({
            "op_code": 5, "trial_id": 0, "param_name": name, "param_value_internal": 0.5,
            "distribution": r#"{"name": "FloatDistribution", "attributes": {"low": 0.0, "high": 1.0, "log": false, "step": null}}"#,
        });
        format!("{line}\n")
    };
    let with_trial = format!("{study}{trial}");
    let with_param = format!("{with_trial}{}", param("x"));
    // (base journal, the op added to it, the op's entries: one for the record
    // plus the entries of the JSON it retains).
    let cases = [
        (
            study.to_owned(),
            concat!(r#"{"op_code":0,"study_name":"t","directions":[1]}"#, "\n").to_owned(),
            2,
        ),
        (with_trial.clone(), trial.to_owned(), 1),
        (with_param, param("y"), 7),
        (
            with_trial,
            concat!(r#"{"op_code":8,"trial_id":0,"user_attr":{"k":1}}"#, "\n").to_owned(),
            1,
        ),
    ];
    for (base, added, entries) in cases {
        let limit = (1..1000)
            .find(|&limit| import_with_model_entries(&base, limit).is_ok())
            .unwrap();
        let extended = format!("{base}{added}");
        let error = import_with_model_entries(&extended, limit + entries - 1).unwrap_err();
        assert!(
            matches!(&error, Error::ResourceLimit { resource, .. }
                if resource == super::importer::IMPORT_MODEL_ENTRIES_RESOURCE),
            "{added}: {error}"
        );
        import_with_model_entries(&extended, limit + entries).unwrap();
    }
}

#[test]
fn operation_and_model_entry_limits_reject_many_small_records() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"many","directions":[1]}"#,
        "\n",
        r#"{"op_code":0,"study_name":"second","directions":[1]}"#,
        "\n",
    );
    let storage = MemStorage::new();
    let error = super::import_journal_with_options(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), 256, 1, 8),
    )
    .unwrap_err();
    assert!(matches!(error, Error::ResourceLimit { .. }));
    assert_eq!(storage.study_count().unwrap(), 0);

    let error = super::import_journal_with_options(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), 256, 2, 2),
    )
    .unwrap_err();
    assert!(matches!(error, Error::ResourceLimit { .. }));
    assert_eq!(storage.study_count().unwrap(), 0);
}

#[test]
fn exact_model_entry_boundary_imports_and_retains_the_study() {
    let line = r#"{"op_code":0,"study_name":"entry-boundary","directions":[1],"ignored":[1,2,3]}"#;
    let text = format!("{line}\n");
    let storage = MemStorage::new();
    assert_resource_limit_rejected(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), line.len(), 1, 7),
        super::importer::IMPORT_MODEL_ENTRIES_RESOURCE,
    );
    assert_whole_line_import(line, 8, "entry-boundary");
}

#[test]
fn exact_model_entry_boundary_counts_object_keys_without_counting_values() {
    // Six entries: four top-level keys, one direction, one nested key; the
    // nested value is not an entry.
    assert_whole_line_import(
        r#"{"op_code":0,"study_name":"object-values","directions":[1],"ignored":{"nested":1}}"#,
        6,
        "object-values",
    );
}

#[test]
fn ignored_entries_count_against_the_limit_before_value_decode() {
    for line in [
        // Thirty-two ignored array values exceed the eight-entry limit.
        format!(
            r#"{{"op_code":0,"study_name":"preflight","directions":[1],"ignored":[{}]}}"#,
            integer_list(32)
        ),
        // A closed nested object leaves room, so only the later padding can
        // trip the limit: the count continues after the object closes.
        format!(
            r#"{{"op_code":0,"study_name":"closed-object","directions":[1],"ignored":{{"nested":0}},"padding":[{}]}}"#,
            integer_list(16)
        ),
    ] {
        assert_line_entry_limit_rejected(&line);
    }
}

#[test]
fn nested_distribution_entries_are_admitted_before_value_decode() {
    let ignored = integer_list(64);
    let distribution = format!(
        r#"{{"name":"FloatDistribution","attributes":{{"low":0.0,"high":2.0,"log":false,"step":null,"ignored":[{ignored}]}}}}"#
    );
    let text = complete_template_journal(&distribution, "1.0");
    let line_bytes = text.lines().map(str::len).max().unwrap();
    let storage = MemStorage::new();

    assert_resource_limit_rejected(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), line_bytes, 2, 64),
        super::importer::IMPORT_MODEL_ENTRIES_RESOURCE,
    );
}

#[test]
fn lexical_depth_matches_the_current_serde_json_boundary() {
    let accepted = nested_arrays(JSON_MAX_FRAMES);
    serde_json::from_str::<serde_json::Value>(&accepted)
        .expect("accepted JSON frame stream must parse");
    let Ok(()) = JsonEntryScanner::new(accepted.as_bytes(), JSON_MAX_FRAMES + 16).scan() else {
        panic!("accepted JSON frame stream must scan successfully");
    };

    for depth in [JSON_MAX_FRAMES + 1, JSON_MAX_FRAMES + 2] {
        let rejected = nested_arrays(depth);
        assert!(matches!(
            JsonEntryScanner::new(rejected.as_bytes(), JSON_MAX_FRAMES + 16).scan(),
            Err(JsonScanError::Malformed)
        ));
        let error = serde_json::from_str::<serde_json::Value>(&rejected).unwrap_err();
        assert!(error.to_string().contains("recursion limit exceeded"));
    }
}

#[test]
fn deep_json_uses_serde_recursion_error_without_growing_admission_stack() {
    let depth = JSON_MAX_FRAMES + 2;
    let nested = nested_arrays(depth);
    let line =
        format!(r#"{{"op_code":0,"study_name":"deep","directions":[1],"ignored":{nested}}}"#);
    let text = format!("{line}\n");
    let storage = MemStorage::new();

    let error = super::import_journal_with_options(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), line.len(), 1, depth + 16),
    )
    .unwrap_err();

    assert!(matches!(error, Error::Storage(reason) if reason.contains("recursion")));
    assert_eq!(storage.study_count().unwrap(), 0);
}

#[test]
fn invalid_json_and_utf8_are_source_errors_before_destination_mutation() {
    let storage = MemStorage::new();
    let error = super::import_journal_with_options(
        Cursor::new(br#"{"op_code":0,"study_name":"bad"}"#),
        &storage,
        bounded_options(128, 128, 4, 8),
    )
    .unwrap_err();
    assert!(matches!(error, Error::Storage(_)));
    assert_eq!(storage.study_count().unwrap(), 0);

    let invalid_utf8 = b"{\xff}\n";
    let error = super::import_journal_with_options(
        Cursor::new(invalid_utf8.as_slice()),
        &storage,
        bounded_options(128, 128, 4, 8),
    )
    .unwrap_err();
    assert!(matches!(error, Error::Storage(reason) if reason.contains("UTF-8")));
    assert_eq!(storage.study_count().unwrap(), 0);
}

#[test]
fn explicit_larger_finite_limits_accept_a_larger_line() {
    let line = format!(
        r#"{{"op_code":0,"study_name":"{}","directions":[1]}}"#,
        "x".repeat(96),
    );
    let text = format!("{line}\n");
    let storage = MemStorage::new();
    let error = super::import_journal_with_options(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), 32, 1, 8),
    )
    .unwrap_err();
    assert!(matches!(error, Error::ResourceLimit { .. }));

    let report = super::import_journal_with_options(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), line.len(), 1, 8),
    )
    .unwrap();
    assert_eq!(report.studies, 1);
}

struct ErrorAfterBytes {
    bytes: Vec<u8>,
    position: usize,
}

impl Read for ErrorAfterBytes {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.position == self.bytes.len() {
            return Err(io::Error::other("injected source read failure"));
        }
        let count = buf.len().min(self.bytes.len() - self.position);
        buf[..count].copy_from_slice(&self.bytes[self.position..self.position + count]);
        self.position += count;
        Ok(count)
    }
}

impl BufRead for ErrorAfterBytes {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.position == self.bytes.len() {
            return Err(io::Error::other("injected source read failure"));
        }
        Ok(&self.bytes[self.position..])
    }

    fn consume(&mut self, amount: usize) {
        self.position = self.position.saturating_add(amount).min(self.bytes.len());
    }
}

#[test]
fn source_read_failure_leaves_destination_unchanged() {
    let line = br#"{"op_code":0,"study_name":"read-error","directions":[1]}"#;
    let reader = ErrorAfterBytes {
        bytes: [line.as_slice(), b"\n"].concat(),
        position: 0,
    };
    let storage = MemStorage::new();
    let error =
        super::import_journal_with_options(reader, &storage, bounded_options(256, 256, 4, 8))
            .unwrap_err();
    assert!(matches!(error, Error::Storage(reason) if reason.contains("injected source")));
    assert_eq!(storage.study_count().unwrap(), 0);
}

#[test]
fn imports_unreserved_study_and_trial_user_attrs_as_json() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"attrs","directions":[1]}"#,
        "\n",
        r#"{"op_code":2,"study_id":0,"user_attr":{"dataset":{"sha":"abc","folds":[1,2]}}}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"note":[true,null,3]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );

    let (storage, report) = import(text);
    assert_eq!(report.incompatible, 0);
    assert_eq!(
        storage.study_user_attrs(StudyId::new(0)).unwrap()["dataset"],
        serde_json::json!({"sha": "abc", "folds": [1, 2]})
    );
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().user_attrs["note"],
        serde_json::json!([true, null, 3])
    );
}

#[test]
fn exported_user_attrs_import_back_without_entering_the_reserved_namespace() {
    let config = StudyConfig::new("attrs-round-trip");
    let mut study_attrs = UserAttrs::new();
    study_attrs.insert("dataset".into(), serde_json::json!({"sha": "abc"}));
    let mut trial = FrozenTrial::new(TrialId::new(7), TrialNumber::new(0), StudyId::new(3), 0);
    trial.state = TrialState::Complete;
    trial.values = Some(vec![1.0]);
    trial
        .user_attrs
        .insert("note".into(), serde_json::json!({"owner": "user"}));
    let mut journal = Vec::new();
    optuna_compat::write_journal_with_attrs(
        &mut journal,
        &config,
        &study_attrs,
        &[ExportTrial::new(&trial, None)],
    )
    .unwrap();

    let storage = MemStorage::new();
    let report = super::import_journal(Cursor::new(journal), &storage).unwrap();
    assert_eq!(report.committed, 1);
    assert_eq!(
        storage.study_user_attrs(StudyId::new(0)).unwrap()["dataset"],
        serde_json::json!({"sha": "abc"})
    );
    let imported = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(
        imported.user_attrs["note"],
        serde_json::json!({"owner": "user"})
    );
    assert!(
        imported
            .user_attrs
            .keys()
            .all(|key| !key.starts_with("atune:"))
    );
}

#[test]
fn exported_constraints_import_as_typed_trial_state() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"constraints","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let storage = Arc::new(MemStorage::new());
    let report = super::import_journal(Cursor::new(text.as_bytes()), storage.as_ref()).unwrap();
    assert_eq!(report.committed, 1);
    assert_eq!(report.incompatible, 0);

    let reader = StudyReader::try_new(storage, StudyId::new(0)).unwrap();
    let trial = reader.snapshot().view().get(TrialNumber::new(0)).unwrap();
    assert_eq!(trial.constraints, vec![0.5]);
}

#[test]
fn public_export_import_snapshot_preserves_constraints_best_and_front() {
    let source_storage = Arc::new(MemStorage::new());
    let source = Study::builder()
        .storage(Arc::clone(&source_storage) as Arc<dyn Storage>)
        .budget(Budget::new_with_trials(2))
        .create(StudyConfig::new("snapshot-round-trip"))
        .unwrap();
    source
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let first = ctx.meta().number.get() == 0;
            let constraints: &[f64] = if first { &[1.0] } else { &[-1.0] };
            ctx.record_constraints(constraints)?;
            let value = if first { 0.0 } else { 1.0 };
            Ok(value.into())
        })
        .unwrap();

    let source_snapshot = source.snapshot().unwrap();
    let source_constraints: Vec<Vec<f64>> = source_snapshot
        .view()
        .all()
        .map(|trial| trial.constraints.clone())
        .collect();
    let source_best = source_snapshot.best_trial().map(|trial| trial.number);
    let source_front: Vec<_> = source_snapshot
        .pareto_front()
        .into_iter()
        .map(|trial| trial.number)
        .collect();

    let mut journal = Vec::new();
    optuna_compat::export_study(&source, &mut journal).unwrap();

    let destination_storage = Arc::new(MemStorage::new());
    let report = super::import_journal(Cursor::new(journal), destination_storage.as_ref()).unwrap();
    assert_eq!(report.committed, 2);
    let destination = StudyReader::try_new(destination_storage, StudyId::new(0)).unwrap();
    let imported_snapshot = destination.snapshot();
    let imported_constraints: Vec<Vec<f64>> = imported_snapshot
        .view()
        .all()
        .map(|trial| trial.constraints.clone())
        .collect();

    assert_eq!(imported_constraints, source_constraints);
    assert_eq!(
        imported_snapshot.best_trial().map(|trial| trial.number),
        source_best
    );
    assert_eq!(
        imported_snapshot
            .pareto_front()
            .into_iter()
            .map(|trial| trial.number)
            .collect::<Vec<_>>(),
        source_front
    );
}

#[test]
fn empty_constraint_vector_remains_undeclared() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"unconstrained","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let storage = MemStorage::new();
    let report = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();

    assert_eq!(report.committed, 1);
    assert_eq!(
        storage
            .get_state(&pareto::constraint_scope(StudyId::new(0), TrialId::new(0),))
            .unwrap(),
        None
    );
}

#[test]
fn non_finite_constraint_is_rejected_before_destination_mutation() {
    let text = format!(
        concat!(
            r#"{{"op_code":0,"study_name":"non-finite-constraint","directions":[1]}}"#,
            "\n",
            "{}",
        ),
        template_trial_line(
            "1.0",
            "{}",
            "{}",
            r#"{"atune:constraints":["@@atune_nonfinite:nan@@"]}"#,
        ),
    );
    let storage = MemStorage::new();
    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

    assert!(matches!(error, Error::Storage(reason) if reason.contains("non-finite")));
    assert_destination_untouched(&storage);
}

#[test]
fn ragged_constraint_widths_abort_before_destination_mutation() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"ragged","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":2.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.25,0.75]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let storage = MemStorage::new();
    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

    assert!(matches!(error, Error::Incompatible { reason, .. } if reason.contains("constraint")));
    assert_destination_untouched(&storage);
}

#[test]
fn incompatible_and_accepted_ragged_rows_abort_before_destination_mutation() {
    let unsupported =
        serde_json::to_string(r#"{"name":"FutureDistribution","attributes":{}}"#).unwrap();
    let text = format!(
        concat!(
            r#"{{"op_code":0,"study_name":"incompatible-ragged","directions":[1]}}"#,
            "\n",
            "{}",
            "{}",
        ),
        template_trial_line(
            "1.0",
            &format!(r#"{{"x":{unsupported}}}"#),
            r#"{"x":0}"#,
            r#"{"atune:constraints":[0.5]}"#,
        ),
        template_trial_line("2.0", "{}", "{}", r#"{"atune:constraints":[0.25,0.75]}"#,),
    );
    let storage = MemStorage::new();
    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

    assert!(
        matches!(error, Error::Incompatible { reason, .. } if reason.contains("ragged constraint widths"))
    );
    assert_destination_untouched(&storage);
}

#[test]
fn two_incompatible_ragged_rows_abort_before_destination_mutation() {
    let unsupported =
        serde_json::to_string(r#"{"name":"FutureDistribution","attributes":{}}"#).unwrap();
    let text = format!(
        concat!(
            r#"{{"op_code":0,"study_name":"only-incompatible-ragged","directions":[1]}}"#,
            "\n",
            "{}",
            "{}",
        ),
        template_trial_line(
            "1.0",
            &format!(r#"{{"x":{unsupported}}}"#),
            r#"{"x":0}"#,
            r#"{"atune:constraints":[0.5]}"#,
        ),
        template_trial_line(
            "2.0",
            &format!(r#"{{"x":{unsupported}}}"#),
            r#"{"x":0}"#,
            r#"{"atune:constraints":[0.25,0.75]}"#,
        ),
    );
    let storage = MemStorage::new();
    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

    assert!(
        matches!(error, Error::Incompatible { reason, .. } if reason.contains("ragged constraint widths"))
    );
    assert_destination_untouched(&storage);
}

#[test]
fn malformed_trial_wins_over_a_later_ragged_constraint_width() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"precedence","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":null,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.25,0.75]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let storage = MemStorage::new();
    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

    assert!(matches!(error, Error::Storage(reason) if reason.contains("complete trial 1")));
    assert_eq!(storage.study_count().unwrap(), 0);
    assert_eq!(storage.trial_count().unwrap(), 0);
}

#[test]
fn constraint_widths_are_independent_between_source_studies() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"one-dimensional","directions":[1]}"#,
        "\n",
        r#"{"op_code":0,"study_name":"two-dimensional","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
        r#"{"op_code":4,"study_id":1,"state":1,"value":2.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.25,0.75]},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let storage = MemStorage::new();
    let report = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();

    assert_eq!(report.studies, 2);
    assert_eq!(report.committed, 2);
    assert_eq!(report.incompatible, 0);
    assert_eq!(
        storage
            .get_state(&pareto::constraint_scope(StudyId::new(0), TrialId::new(0),))
            .unwrap()
            .unwrap()
            .decode::<TrialConstraints>()
            .unwrap()
            .values,
        vec![0.5]
    );
    assert_eq!(
        storage
            .get_state(&pareto::constraint_scope(StudyId::new(1), TrialId::new(1),))
            .unwrap()
            .unwrap()
            .decode::<TrialConstraints>()
            .unwrap()
            .values,
        vec![0.25, 0.75]
    );
}

#[test]
fn deleted_study_skips_constraint_metadata_and_width_validation() {
    let text = format!(
        concat!(
            r#"{{"op_code":0,"study_name":"deleted","directions":[1]}}"#,
            "\n",
            "{}",
            "{}",
            "{}",
            r#"{{"op_code":1,"study_id":0}}"#,
            "\n",
            r#"{{"op_code":0,"study_name":"surviving","directions":[1]}}"#,
            "\n",
            "{}",
        ),
        template_trial_line("1.0", "{}", "{}", r#"{"atune:constraints":[0.5]}"#),
        template_trial_line("2.0", "{}", "{}", r#"{"atune:constraints":[0.25,0.75]}"#,),
        template_trial_line("3.0", "{}", "{}", r#"{"atune:constraints":"historical"}"#,),
        template_trial_line_for_study(1, "4.0", "{}", "{}", r#"{"atune:constraints":[-1.0]}"#,),
    );
    let storage = MemStorage::new();
    let report = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();

    assert_eq!(report.parsed, 4);
    assert_eq!(report.studies, 1);
    assert_eq!(report.attempted, 1);
    assert_eq!(report.committed, 1);
    assert_eq!(report.incompatible, 4);
    assert_eq!(storage.study_count().unwrap(), 1);
    assert_eq!(storage.trial_count().unwrap(), 1);
    let surviving = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(surviving.single_objective_value(), Some(4.0));
    assert_eq!(
        storage
            .get_state(&pareto::constraint_scope(StudyId::new(0), TrialId::new(0),))
            .unwrap()
            .unwrap()
            .decode::<TrialConstraints>()
            .unwrap()
            .values,
        vec![-1.0]
    );
    let _ = storage
        .get_trial(TrialId::new(1))
        .expect_err("trial 1 must not exist");
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FaultPoint {
    Constraints,
    Report,
    Terminal,
    AbandonRace,
}

struct FaultState {
    point: FaultPoint,
    fired: bool,
    raw_trial_calls: usize,
    atomic_calls: usize,
    study_create_calls: usize,
}

/// A `MemStorage` wrapper used to exercise capability selection and batch
/// publication without changing production backends.
struct FaultStorage {
    inner: Arc<MemStorage>,
    lifecycle: FaultLifecycle,
    atomic: bool,
    late_failure: bool,
    study_failure: Option<usize>,
}

struct FaultLifecycle {
    inner: Arc<MemStorage>,
    state: Arc<Mutex<FaultState>>,
}

impl FaultStorage {
    fn new(point: FaultPoint) -> Self {
        Self::new_with_atomic(point, false)
    }

    fn new_with_atomic(point: FaultPoint, atomic: bool) -> Self {
        let inner = Arc::new(MemStorage::new());
        let state = Arc::new(Mutex::new(FaultState {
            point,
            fired: false,
            raw_trial_calls: 0,
            atomic_calls: 0,
            study_create_calls: 0,
        }));
        Self {
            inner: Arc::clone(&inner),
            lifecycle: FaultLifecycle { inner, state },
            atomic,
            late_failure: false,
            study_failure: None,
        }
    }

    fn new_with_late_failure(point: FaultPoint) -> Self {
        let mut storage = Self::new_with_atomic(point, true);
        storage.late_failure = true;
        storage
    }

    fn new_with_study_failure(fail_at: usize) -> Self {
        let mut storage = Self::new_with_atomic(FaultPoint::Terminal, true);
        storage.study_failure = Some(fail_at);
        storage
    }

    fn raw_trial_calls(&self) -> usize {
        self.lifecycle.state.lock().unwrap().raw_trial_calls
    }

    fn mark_raw_trial_call(&self) {
        self.lifecycle.state.lock().unwrap().raw_trial_calls += 1;
    }

    fn atomic_calls(&self) -> usize {
        self.lifecycle.state.lock().unwrap().atomic_calls
    }
}

impl FaultLifecycle {
    fn backend(&self) -> &dyn TrialLifecycleStorage {
        self.inner.trial_lifecycle().unwrap()
    }

    fn take(&self, point: FaultPoint) -> bool {
        let mut state = self.state.lock().unwrap();
        if state.point == point && !state.fired {
            state.fired = true;
            true
        } else {
            false
        }
    }
}

impl Storage for FaultStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        let mut state = self.lifecycle.state.lock().unwrap();
        let index = state.study_create_calls;
        state.study_create_calls += 1;
        let should_fail = self.study_failure == Some(index);
        drop(state);
        if should_fail {
            return Err(Error::Storage(format!(
                "injected study creation failure at index {index}"
            )));
        }
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        self.mark_raw_trial_call();
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.mark_raw_trial_call();
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        self.mark_raw_trial_call();
        self.inner.write_params(trial, batch)
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.mark_raw_trial_call();
        self.inner.report(trial, step, values)
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.mark_raw_trial_call();
        self.inner.set_values(trial, values)
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.mark_raw_trial_call();
        self.inner.set_error(trial, message)
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.mark_raw_trial_call();
        self.inner.heartbeat(trial, now_millis)
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(&self.lifecycle)
    }

    fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
        self.atomic.then_some(self)
    }

    fn sync(&self, study: StudyId, cursor: StorageCursor) -> Result<SyncPage> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

impl TrialLifecycleStorage for FaultLifecycle {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        self.backend().reserve_and_create_if_budget(request)
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        if self.take(FaultPoint::AbandonRace) {
            return Ok(false);
        }
        self.backend().abandon(request)
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.backend().observe(trial)
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        self.backend().claim(request)
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        self.backend().renew(request)
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        self.backend().fail_stale(request)
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        if matches!(&request.mutation, FencedMutation::PutConstraints { .. })
            && self.take(FaultPoint::Constraints)
        {
            return Err(Error::Incompatible {
                param: "constraints".to_owned(),
                reason: "injected post-claim incompatibility".to_owned(),
            });
        }
        if matches!(&request.mutation, FencedMutation::Report { .. })
            && self.take(FaultPoint::Report)
        {
            return Err(Error::Storage("injected fenced report failure".to_owned()));
        }
        self.backend().fenced_mutate(request)
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        self.backend().terminal(request)
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        if self.take(FaultPoint::Terminal) {
            return Err(Error::Storage("injected terminal failure".to_owned()));
        }
        self.backend().terminal_with_intent(request, intent)
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.backend().advance_outbox(request)
    }
}

impl AtomicImportStorage for FaultStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        self.lifecycle.state.lock().unwrap().atomic_calls += 1;
        if let Some(fail_at) = self.study_failure {
            // Forward a failure from an isolated faulting shadow. This
            // wrapper probe does not prove a real backend rollback.
            let mut shadow = Self::new_with_atomic(FaultPoint::Terminal, false);
            shadow.study_failure = Some(fail_at);
            return import_batch::apply_import_batch(&shadow, batch);
        }
        if !self.late_failure {
            return self.inner.import_batch(batch);
        }

        // Force a backend-only late constraint conflict after the importer
        // has submitted one complete batch. MemStorage must roll back its
        // private shadow, including the newly allocated study/trials.
        let mut late = batch.clone();
        if late.trials.len() < 2 {
            return Err(Error::Storage(
                "late-failure probe requires two staged trials".to_owned(),
            ));
        }
        late.trials[0].constraints = Some(vec![0.5]);
        late.trials[1].constraints = Some(vec![0.25, 0.75]);
        self.inner.import_batch(&late)
    }
}

fn complete_template_journal(distribution: &str, internal: &str) -> String {
    let distribution = serde_json::to_string(distribution).unwrap();
    format!(
        concat!(
            "{{\"op_code\":0,\"study_name\":\"faults\",\"directions\":[1]}}\n",
            "{{\"op_code\":4,\"study_id\":0,\"state\":1,\"value\":1.0,\"values\":null,",
            "\"distributions\":{{\"x\":{distribution}}},\"params\":{{\"x\":{internal}}},",
            "\"user_attrs\":{{}},\"system_attrs\":{{}},\"intermediate_values\":{{}}}}\n"
        ),
        distribution = distribution,
        internal = internal,
    )
}

/// Template helper exercising native system constraint attrs.
fn system_template(system: JsonValue) -> String {
    let mut op: JsonValue =
        serde_json::from_str(&template_trial_line("1.0", "{}", "{}", "{}")).unwrap();
    op["system_attrs"] = system;
    format!("{op}\n")
}

include!("tests/outcome_mapping.rs");

/// Optuna always writes `log` as a boolean, so anything else is a
/// malformed journal, as a non-numeric `step` is, instead of silently turning
/// a log-scale parameter linear.
#[test]
fn a_non_boolean_log_attribute_is_malformed() {
    for name in ["FloatDistribution", "IntDistribution"] {
        let doc = |log: &str| -> JsonValue {
            serde_json::from_str(&format!(
                r#"{{"name":"{name}","attributes":{{"low":1,"high":100,{log}}}}}"#
            ))
            .unwrap()
        };
        for log in [r#""log":"true""#, r#""log":1"#, r#""log":null"#] {
            let error = super::importer::map_distribution(&doc(log), 10.0, "x").unwrap_err();
            assert!(
                matches!(&error, Error::Storage(message) if message.contains("log is not a boolean")),
                "{name} {log}: {error}"
            );
        }
        let (logged, _) =
            super::importer::map_distribution(&doc(r#""log":true"#), 10.0, "x").unwrap();
        let (absent, _) =
            super::importer::map_distribution(&doc(r#""unused":0"#), 10.0, "x").unwrap();
        let (linear, _) =
            super::importer::map_distribution(&doc(r#""log":false"#), 10.0, "x").unwrap();
        assert_ne!(logged, linear, "{name}");
        assert_eq!(absent, linear, "{name}");
    }
}

include!("tests/replay_rules.rs");
include!("tests/conversion_pins.rs");

#[test]
fn study_system_attrs_and_unknown_op_codes_are_counted_skips() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"s","directions":[1]}"#,
        "\n",
        r#"{"op_code":3,"study_id":0,"system_attr":{"sampler":1}}"#,
        "\n",
        r#"{"op_code":99}"#,
        "\n",
    );
    let (storage, report) = import(text);
    assert_eq!(report.studies, 1);
    assert_eq!(report.incompatible, 2);
    assert_eq!(storage.study_count().unwrap(), 1);

    for (text, expected) in [
        (
            r#"{"op_code":3,"study_id":0,"system_attr":{}}"#,
            "SET_STUDY_SYSTEM_ATTR references an unknown study_id",
        ),
        (
            r#"{"op_code":3,"system_attr":{}}"#,
            "SET_STUDY_SYSTEM_ATTR has no valid study_id",
        ),
        (r#"{"study_id":0}"#, "operation has no integer op_code"),
    ] {
        let error =
            super::import_journal(Cursor::new(text.as_bytes()), &MemStorage::new()).unwrap_err();
        assert!(
            matches!(&error, Error::Storage(message) if message.contains(expected)),
            "{text}: {error}"
        );
    }
}

#[test]
fn over_line_and_source_are_typed_limits_before_destination_mutation() {
    let line = r#"{"op_code":0,"study_name":"over","directions":[1]}"#;
    let text = format!("{line}\n");
    let storage = MemStorage::new();
    let error = super::import_journal_with_options(
        Cursor::new(text.as_bytes()),
        &storage,
        bounded_options(text.len(), line.len() - 1, 1, 8),
    )
    .unwrap_err();
    assert!(matches!(error, Error::ResourceLimit { .. }));
    assert_eq!(storage.study_count().unwrap(), 0);

    let extra = format!("{line}\n\n");
    let error = super::import_journal_with_options(
        Cursor::new(extra.as_bytes()),
        &storage,
        bounded_options(text.len(), line.len(), 2, 8),
    )
    .unwrap_err();
    assert!(matches!(error, Error::ResourceLimit { .. }));
    assert_eq!(storage.study_count().unwrap(), 0);
}
