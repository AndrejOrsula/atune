//! Unit tests for the parts of the backend that are not expressible through
//! the [`Storage`] trait: the column encodings, the schema-version ladder, and
//! the claims the module documentation makes about `SQLite` itself.
//!
//! The trait-level contract is asserted by the shared conformance suite, which
//! runs against this backend in `tests/sqlite_storage.rs`.

#![expect(
    clippy::unreachable,
    clippy::too_many_lines,
    reason = "tests reject impossible variants with `unreachable!`, and some cover many columns"
)]

use super::encode::{TAG_NAN, TAG_NEG_ZERO};
use super::schema::SCHEMA_VERSION;
use super::snapshot::SnapshotStatement;
use super::{MAX_BUSY_TIMEOUT_MILLIS, SqliteOptions, SqliteStorage, encode};
use crate::checkpoint;
#[cfg(feature = "importance")]
use crate::importance;
#[cfg(feature = "optuna-compat")]
use crate::optuna_compat;
use crate::test_support::TempDir;
use atune_core::attrs::UserAttrs;
use atune_core::clock::ManualClock;
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::pareto::{CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints};
use atune_core::seed_protocol::{
    Aggregate, FAN_BLOB_KIND, FAN_BLOB_VERSION, ReplicateFan, ReplicateResult, SeedProtocol,
};
use atune_core::space::{
    Distribution, Open, ParamSpec, ParamValue, Scale, SpacePolicy, SpaceSchema,
};
use atune_core::storage::finalization::{
    FinalizationAcquireRequest, FinalizationHold, FinalizationObservation, FinalizationToken,
};
use atune_core::storage::{
    AtomicImportStorage, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizationIntent, FinalizedStateRequest, ImportBatch, ImportOutcome,
    ImportStudy, ImportTrial, OutboxAdvanceRequest, OutboxEffectIntent, OutboxEffectKey, OutboxKey,
    OutboxPhase, ParamWrite, RenewRequest, ReplacementOutcome, ReplacementSpec, ReservationOutcome,
    ReserveAndCreateRequest, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, Storage,
    StudyCreateOutcome, StudyLoadOutcome, StudySummary, TerminalOutcome, TerminalRequest,
    TrialOwnerToken, TrialReservation, finalization,
};
use atune_core::study::{Direction, StudyBuilder, StudyConfig, StudyReader};
use atune_core::telemetry::{Metric, Outcome};
use atune_core::trial::{Intermediate, TrialDelta, TrialState, TrialTemplate};
use atune_core::{OperationId, error, pareto, seed_protocol, storage, telemetry};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fmt::Debug;
#[cfg(feature = "optuna-compat")]
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier, Mutex};
use std::{fs, thread};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Record};
use tracing::{Metadata, Subscriber, span, subscriber};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct SnapshotMetric {
    metric: String,
    outcome: String,
    value: Option<u64>,
    operation: Option<u64>,
}

impl Visit for SnapshotMetric {
    fn record_debug(&mut self, _field: &Field, _value: &dyn Debug) {}

    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "metric" => value.clone_into(&mut self.metric),
            "outcome" => value.clone_into(&mut self.outcome),
            _ => {}
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "value" => self.value = Some(value),
            "operation" => self.operation = Some(value),
            _ => {}
        }
    }
}

#[derive(Debug, Clone)]
struct SnapshotMetricCapture(Arc<Mutex<Vec<SnapshotMetric>>>);

impl Subscriber for SnapshotMetricCapture {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target() == telemetry::METRICS_TARGET
    }

    fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }

    fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut metric = SnapshotMetric::default();
        event.record(&mut metric);
        self.0.lock().expect("metric capture lock").push(metric);
    }

    fn enter(&self, _span: &span::Id) {}

    fn exit(&self, _span: &span::Id) {}
}

// =========================================================================
// what `SQLite`'s REAL actually does — measured, not assumed
// =========================================================================

/// The module documentation claims a `REAL` column round-trips every finite
/// value and both infinities bit-exactly, and that exactly two values it
/// cannot carry ride a tag instead. That is a claim about **`SQLite`**, so it is
/// measured here: if a future `SQLite` changed either behaviour, the encoding
/// would be silently wrong and this test is the only thing that would notice.
#[test]
fn sqlite_real_holds_what_we_say_it_holds() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch("CREATE TABLE t(id INTEGER PRIMARY KEY, v REAL) STRICT;")
        .unwrap();
    let round_trip = |value: f64| -> Option<f64> {
        conn.execute("DELETE FROM t", []).unwrap();
        conn.execute("INSERT INTO t VALUES (1, ?1)", [value])
            .unwrap();
        conn.query_row("SELECT v FROM t WHERE id = 1", [], |row| row.get(0))
            .unwrap()
    };

    // Survives exactly: every finite value, subnormals and both infinities.
    for value in [
        0.0,
        1.0,
        -1.0,
        0.1,
        f64::MIN_POSITIVE,
        5e-324,
        f64::MAX,
        f64::MIN,
        4_503_599_627_370_497.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let back = round_trip(value).expect("a REAL column returns a value");
        assert_eq!(
            back.to_bits(),
            value.to_bits(),
            "REAL lost bits for {value:e}"
        );
    }

    // Does NOT survive: NaN becomes NULL, and -0.0 loses its sign to the
    // store-a-whole-float-as-an-integer optimization. These two are exactly the
    // set `split_f64` diverts into the tag column.
    assert_eq!(round_trip(f64::NAN), None, "SQLite stores NaN as NULL");
    assert_eq!(
        round_trip(-0.0).map(f64::to_bits),
        Some(0.0_f64.to_bits()),
        "SQLite drops the sign of -0.0"
    );
}

/// A wide bit-pattern sweep: no `f64` drifts through the encoding, except that
/// a `NaN` reads back as *a* `NaN` rather than as the same one (see
/// [`nan_payloads_are_not_preserved`]).
#[test]
fn every_float_round_trips_through_the_encoding() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch("CREATE TABLE t(i INTEGER PRIMARY KEY, v REAL, tag TEXT) STRICT;")
        .unwrap();

    let mut state: u64 = 0x243f_6a88_85a3_08d3;
    let mut checked = 0_u32;
    let mut nans = 0_u32;
    for i in 0..20_000_i64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let value = f64::from_bits(state);
        let (real, tag) = encode::split_f64(value);
        conn.execute(
            "INSERT INTO t VALUES (?1, ?2, ?3)",
            rusqlite::params![i, real, tag],
        )
        .unwrap();
        let (real, tag): (Option<f64>, Option<String>) = conn
            .query_row("SELECT v, tag FROM t WHERE i = ?1", [i], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .unwrap();
        let back = encode::join_f64("a swept value", real, tag.as_deref()).unwrap();
        if value.is_nan() {
            assert!(back.is_nan(), "a NaN must come back as a NaN");
            nans += 1;
        } else {
            assert_eq!(
                back.to_bits(),
                value.to_bits(),
                "bit pattern {:016x} drifted",
                value.to_bits()
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 20_000);
    assert!(nans > 0, "the sweep must actually reach some NaNs");
}

/// The one documented exception to bit-exactness: a `NaN`'s payload and sign
/// are **not** preserved — every `NaN` reads back as `f64::NAN`.
///
/// This is deliberate and matches the journal backend, which writes the JSON
/// string `"NaN"`: no atune API can observe a payload (`is_nan`, every
/// comparison and every arithmetic operation ignore it), and keeping two
/// backends interchangeable is worth more than a bit pattern nothing reads.
/// Pinned so the choice stays a choice.
#[test]
fn nan_payloads_are_not_preserved() {
    let signalling = f64::from_bits(0xfff0_84cd_1120_ce01);
    assert!(signalling.is_nan() && signalling.is_sign_negative());
    let (real, tag) = encode::split_f64(signalling);
    let back = encode::join_f64("a NaN", real, tag).unwrap();
    assert!(back.is_nan());
    assert_ne!(back.to_bits(), signalling.to_bits());
    assert_eq!(back.to_bits(), f64::NAN.to_bits());
}

#[test]
fn the_two_untellable_floats_travel_as_tags() {
    assert_eq!(encode::split_f64(f64::NAN), (None, Some(TAG_NAN)));
    assert_eq!(encode::split_f64(-0.0), (None, Some(TAG_NEG_ZERO)));
    assert_eq!(encode::split_f64(0.0), (Some(0.0), None));
    assert_eq!(
        encode::split_f64(f64::INFINITY),
        (Some(f64::INFINITY), None)
    );

    assert!(encode::join_f64("x", None, Some(TAG_NAN)).unwrap().is_nan());
    assert!(
        encode::join_f64("x", None, Some(TAG_NEG_ZERO))
            .unwrap()
            .is_sign_negative()
    );
    // Neither column set, or both, is corruption — reported, never guessed at.
    let _ = encode::join_f64("x", None, None).unwrap_err();
    let _ = encode::join_f64("x", Some(1.0), Some("nonsense")).unwrap_err();
}

// =========================================================================
// the u64 / i64 encoding
// =========================================================================

#[test]
fn u64_survives_the_signed_column() {
    for value in [
        0,
        1,
        u64::from(u32::MAX),
        1_700_000_000_000,
        i64::MAX as u64,
        u64::MAX,
    ] {
        assert_eq!(
            encode::to_u64(encode::to_i64(value)),
            value,
            "{value} did not round-trip"
        );
    }
}

/// A cursor above `i64::MAX` must mean "beyond everything", not wrap to a
/// negative bound and return the whole study.
#[test]
fn a_cursor_from_the_future_saturates_instead_of_wrapping() {
    assert_eq!(encode::seq_bound(0), 0);
    assert_eq!(encode::seq_bound(7), 7);
    assert_eq!(encode::seq_bound(u64::MAX), i64::MAX);
    assert_eq!(encode::seq_bound(u64::MAX / 2), i64::MAX);
}

// =========================================================================
// enum encodings
// =========================================================================

#[test]
fn every_trial_state_round_trips_through_its_text() {
    for state in [
        TrialState::Waiting,
        TrialState::Running,
        TrialState::Paused,
        TrialState::Complete,
        TrialState::Pruned,
        TrialState::Failed,
    ] {
        assert_eq!(encode::state_from_text(state.as_str()).unwrap(), state);
    }
    let _ = encode::state_from_text("zombie").unwrap_err();
}

/// The text columns hold the exact spellings people query by, so a change to
/// the core enums' text cannot silently rewrite stored rows.
#[test]
fn directions_and_states_are_stored_as_their_stable_text() {
    use atune_core::study::Direction;

    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let config = StudyConfig::new("spelling")
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap();
    let study = storage.create_study(config).unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    let state = |conn: &Connection| -> String {
        conn.query_row(
            "SELECT state FROM trial WHERE id = ?1",
            [encode::to_i64(trial.get())],
            |row| row.get(0),
        )
        .unwrap()
    };
    {
        let conn = storage.lock().unwrap();
        let directions: String = conn
            .query_row(
                "SELECT directions FROM study WHERE id = ?1",
                [encode::to_i64(study.get())],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(directions, "minimize,maximize");
        assert_eq!(state(&conn), "waiting");
    }
    storage
        .try_transition(trial, TrialState::Waiting, TrialState::Running)
        .unwrap();
    assert_eq!(state(&storage.lock().unwrap()), "running");
    for (state, text) in [
        (TrialState::Waiting, "waiting"),
        (TrialState::Running, "running"),
        (TrialState::Paused, "paused"),
        (TrialState::Complete, "complete"),
        (TrialState::Pruned, "pruned"),
        (TrialState::Failed, "failed"),
    ] {
        assert_eq!(encode::state_from_text(text).unwrap(), state);
    }
}

#[test]
fn every_param_value_round_trips_through_its_columns() {
    for value in [
        ParamValue::F64(0.5),
        ParamValue::F64(f64::NAN),
        ParamValue::F64(-0.0),
        ParamValue::I64(i64::MIN),
        ParamValue::Cat(u32::MAX),
        ParamValue::Bool(true),
        ParamValue::Bool(false),
    ] {
        let (kind, num, tag, int_value) = encode::param_columns(&value);
        let back = encode::param_from_columns("p", kind, num, tag, int_value).unwrap();
        match (value, back) {
            (ParamValue::F64(a), ParamValue::F64(b)) => assert_eq!(a.to_bits(), b.to_bits()),
            (a, b) => assert_eq!(a, b),
        }
    }
    let _ = encode::param_from_columns("p", "quaternion", None, None, None).unwrap_err();
    let _ = encode::param_from_columns("p", "i64", None, None, None).unwrap_err();
}

/// Scope keys must be distinct for every scope the model has — including the
/// pair a naive encoding collapses: `Named(study, "")` and `Study(study)`.
#[test]
fn scopes_are_distinct_primary_keys() {
    let study = StudyId::new(3);
    let keys = [
        Scope::Study(study),
        Scope::Sampler(study),
        Scope::Scheduler(study),
        Scope::Trial(TrialId::new(3)),
        Scope::Named(study, String::new()),
        Scope::Named(study, "left".to_owned()),
    ]
    .iter()
    .map(|scope| {
        let (kind, owner, name) = encode::scope_key(scope);
        (kind, owner, name.to_owned())
    })
    .collect::<BTreeSet<_>>();
    assert_eq!(keys.len(), 6, "two scopes collided on one primary key");
}

#[test]
fn study_catalog_validates_candidates_and_resolves_exact_names() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let catalog = storage
        .study_catalog()
        .expect("SQLite exposes StudyCatalog");
    let cfg = StudyConfig::new("catalog").with_seed(17);

    let id = match catalog.create_if_empty(cfg.clone()).unwrap() {
        StudyCreateOutcome::Created(id) => id,
        StudyCreateOutcome::Occupied => panic!("an empty catalog must be created"),
    };
    assert_eq!(id, StudyId::new(1));
    assert_eq!(
        catalog
            .create_if_empty(StudyConfig::new("ignored"))
            .unwrap(),
        StudyCreateOutcome::Occupied
    );
    assert_eq!(
        catalog.list_studies().unwrap(),
        vec![StudySummary::new(id, "catalog")]
    );
    assert_eq!(
        catalog.find_by_name("catalog").unwrap(),
        StudyLoadOutcome::Loaded(id)
    );
    assert_eq!(
        catalog.find_by_name("Catalog").unwrap(),
        StudyLoadOutcome::NotFound
    );
    assert_eq!(storage.study_config(id).unwrap(), cfg);

    let duplicate = storage.create_study(StudyConfig::new("catalog")).unwrap();
    assert_ne!(duplicate, id);
    assert_eq!(
        catalog.find_by_name("catalog").unwrap(),
        StudyLoadOutcome::Conflict
    );
    let other = storage.create_study(StudyConfig::new("alpha")).unwrap();
    assert_eq!(
        catalog.list_studies().unwrap(),
        vec![
            StudySummary::new(id, "catalog"),
            StudySummary::new(duplicate, "catalog"),
            StudySummary::new(other, "alpha"),
        ]
    );

    let invalid = StudyConfig::new("invalid")
        .with_seed_protocol(SeedProtocol::new().with_aggregate(Aggregate::MeanMinusStd(f64::NAN)));
    assert!(matches!(
        catalog.create_if_empty(invalid),
        Err(Error::InvalidSpace(_))
    ));
    assert_eq!(catalog.list_studies().unwrap().len(), 3);
}

// =========================================================================
// the schema and its version
// =========================================================================

#[test]
fn a_fresh_database_is_stamped_with_the_current_version() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let conn = storage.lock().unwrap();
    let version: i64 = conn
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    assert_eq!(version, i64::from(SCHEMA_VERSION));

    let mirrored: String = conn
        .query_row(
            "SELECT value FROM atune_meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(mirrored, SCHEMA_VERSION.to_string());

    let writer: String = conn
        .query_row(
            "SELECT value FROM atune_meta WHERE key = 'created_by'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(writer.starts_with("atune "), "{writer}");
}

/// Re-running the ladder on an up-to-date database is a no-op, so opening an
/// existing study twice cannot re-create its tables.
#[test]
fn migrating_an_up_to_date_database_changes_nothing() {
    let mut conn = Connection::open_in_memory().unwrap();
    super::schema::migrate(&mut conn).unwrap();
    let before: i64 = conn
        .query_row("SELECT count(*) FROM sqlite_schema", [], |row| row.get(0))
        .unwrap();
    super::schema::migrate(&mut conn).unwrap();
    let after: i64 = conn
        .query_row("SELECT count(*) FROM sqlite_schema", [], |row| row.get(0))
        .unwrap();
    assert_eq!(before, after);
    assert!(before > 0);
}

#[test]
fn v6_migration_adds_empty_user_attrs_without_losing_existing_rows() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage.create_study(StudyConfig::new("legacy-v6")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();

    {
        let mut conn = storage.lock().unwrap();
        conn.execute_batch(
            "ALTER TABLE study DROP COLUMN user_attrs;
             ALTER TABLE trial DROP COLUMN user_attrs;
             UPDATE atune_meta SET value = '6' WHERE key = 'schema_version';
             PRAGMA user_version = 6;",
        )
        .unwrap();
        super::schema::migrate(&mut conn).unwrap();
    }

    assert_eq!(storage.study_config(study).unwrap().name(), "legacy-v6");
    assert!(storage.study_user_attrs(study).unwrap().is_empty());
    assert!(storage.get_trial(trial.id).unwrap().user_attrs.is_empty());
}

#[test]
fn a_legacy_stamp_with_existing_user_attrs_does_not_add_columns_twice() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("legacy-stamped-v6"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap();

    {
        let mut conn = storage.lock().unwrap();
        conn.execute_batch(
            "UPDATE atune_meta SET value = '6' WHERE key = 'schema_version';
             PRAGMA user_version = 6;",
        )
        .unwrap();
        super::schema::migrate(&mut conn).unwrap();
    }

    assert!(storage.study_user_attrs(study).unwrap().is_empty());
    assert!(storage.get_trial(trial.id).unwrap().user_attrs.is_empty());
}

#[test]
fn a_partial_v7_upgrade_adds_only_the_missing_user_attrs_column() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("partial-v7"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap();

    {
        let mut conn = storage.lock().unwrap();
        conn.execute_batch(
            "ALTER TABLE trial DROP COLUMN user_attrs;
             UPDATE atune_meta SET value = '6' WHERE key = 'schema_version';
             PRAGMA user_version = 6;",
        )
        .unwrap();
        super::schema::migrate(&mut conn).unwrap();
    }

    assert!(storage.study_user_attrs(study).unwrap().is_empty());
    assert!(storage.get_trial(trial.id).unwrap().user_attrs.is_empty());
}

/// Re-running the ladder on an up-to-date database writes **nothing** — not
/// even the `created_by` stamp it used to re-issue on every open.
///
/// That unconditional `INSERT OR IGNORE` made a `chmod 444` study file
/// impossible to open at all, which is the same class of bug already fixed for the
/// journal's read commands. `total_changes` counts every row the connection has
/// ever inserted, updated or deleted, so it is the exact instrument: a no-op
/// migration must not move it.
#[test]
fn migrating_an_up_to_date_database_writes_nothing() {
    let mut conn = Connection::open_in_memory().unwrap();
    super::schema::migrate(&mut conn).unwrap();
    let before = conn.total_changes();
    super::schema::migrate(&mut conn).unwrap();
    assert_eq!(
        conn.total_changes(),
        before,
        "an up-to-date migration must write nothing"
    );
}

/// A read-only handle may not migrate, so a database that needs one is a clean
/// typed error naming the way out — never a "no such table" from the first
/// query.
#[test]
fn a_read_only_handle_refuses_a_database_that_needs_migrating() {
    let conn = Connection::open_in_memory().unwrap();
    let err = super::schema::check_readable(&conn).unwrap_err();
    let Error::Storage(message) = &err else {
        panic!("expected Error::Storage, got {err:?}");
    };
    assert!(
        message.contains("must be migrated") && message.contains("SqliteStorage::try_new"),
        "{message}"
    );

    // …and the newer-file refusal is the same one `open` gives.
    conn.execute_batch(&format!("PRAGMA user_version = {};", SCHEMA_VERSION + 1))
        .unwrap();
    let err = super::schema::check_readable(&conn).unwrap_err();
    assert!(err.to_string().contains(&(SCHEMA_VERSION + 1).to_string()));
}

/// A busy timeout above `i32::MAX` milliseconds must be clamped, not fed to
/// `rusqlite`'s `try_into().expect("too big")` — which would abort the caller's
/// thread from a library path.
#[test]
fn an_absurd_busy_timeout_is_clamped_rather_than_a_panic() {
    for millis in [
        MAX_BUSY_TIMEOUT_MILLIS,
        MAX_BUSY_TIMEOUT_MILLIS + 1,
        u64::MAX,
        u64::from(u32::MAX),
    ] {
        let storage = SqliteStorage::try_new_in_memory_with_options(
            SqliteOptions::new().busy_timeout_millis(millis),
        )
        .unwrap_or_else(|err| panic!("busy_timeout_millis({millis}) failed: {err}"));
        // The handle is usable, which is the point: no panic, no error, just a
        // timeout nobody will ever reach.
        storage.create_study(StudyConfig::new("patient")).unwrap();
    }
}

/// A database written by a **newer** atune is refused, naming both versions.
/// Never a silent misparse: that is the one failure a storage backend may not
/// have.
#[test]
fn a_newer_schema_version_is_refused_not_guessed_at() {
    let mut conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(&format!("PRAGMA user_version = {};", SCHEMA_VERSION + 1))
        .unwrap();
    let err = super::schema::migrate(&mut conn).unwrap_err();
    let Error::Storage(message) = &err else {
        panic!("expected Error::Storage, got {err:?}");
    };
    assert!(
        message.contains(&(SCHEMA_VERSION + 1).to_string())
            && message.contains(&SCHEMA_VERSION.to_string()),
        "the refusal must name both versions: {message}"
    );
}

// =========================================================================
// `report` is the RL write path, so its cost is part of the contract
// =========================================================================

/// Writing an *n*-point learning curve must cost O(n log n), not O(n²).
///
/// `report` runs exactly two lookups against `trial_report`: "is this step
/// already recorded?" and "what is the next ordinal?". Both used to be table
/// scans — there was no index on `(trial, step)` and the ordinal came from a
/// `count(*)` — so a curve of *n* points cost O(n²). Measured on the code
/// before the fix (release, one trial): 500 reports 30.2 ms, 1 000 → 54.1 ms,
/// 2 000 → 236.1 ms, 4 000 → 842.6 ms, i.e. 60 → 211 µs/report. After:
/// 38 µs/report, **flat** from 500 to 4 000.
///
/// A wall-clock assertion would be flaky, so what is pinned here is the reason:
/// the query **plans**. `EXPLAIN QUERY PLAN` says `SEARCH` for an index lookup
/// and `SCAN` for a walk of the table, and a lost index turns one into the
/// other. Deleting `trial_report_by_step` or restoring the `count(*)` fails
/// this test.
#[test]
fn writing_a_learning_curve_is_not_quadratic() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let conn = storage.lock().unwrap();
    let plan = |query: &str| -> String {
        conn.prepare(&format!("EXPLAIN QUERY PLAN {query}"))
            .unwrap()
            .query_map([], |row| row.get::<_, String>(3))
            .unwrap()
            .map(Result::unwrap)
            .collect::<Vec<_>>()
            .join("; ")
    };

    // 1. the step lookup rides the UNIQUE index this fix added…
    let step = plan("SELECT ord FROM trial_report WHERE trial = 1 AND step = 2");
    assert!(
        step.contains("SEARCH") && step.contains("trial_report_by_step"),
        "the step lookup must use trial_report_by_step, not scan: {step}"
    );
    assert!(!step.contains("SCAN"), "{step}");

    // 2. …and the ordinal is a seek to the end of the trial's key range.
    let ordinal = plan("SELECT coalesce(max(ord) + 1, 0) FROM trial_report WHERE trial = 1");
    assert!(
        ordinal.contains("SEARCH"),
        "the ordinal must be an index seek, not a scan: {ordinal}"
    );
    assert!(!ordinal.contains("SCAN"), "{ordinal}");
}

/// The `(trial, step)` index is `UNIQUE` because that is also the invariant:
/// a step is recorded at most once per trial, and a repeat overwrites it in
/// place rather than appending a second row.
///
/// Long enough that a quadratic implementation would be visible, and it walks
/// the steps out of order so "the ordinal is acceptance order, not step order"
/// is asserted rather than assumed.
#[test]
fn a_long_curve_keeps_dense_ordinals_and_overwrites_repeats() {
    const POINTS: u16 = 400;
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage.create_study(StudyConfig::new("curve")).unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    storage
        .try_transition(trial, TrialState::Waiting, TrialState::Running)
        .unwrap();

    // Descending steps: acceptance order and step order disagree everywhere.
    for i in 0..POINTS {
        storage
            .report(trial, u64::from(POINTS - i), &[f64::from(i)])
            .unwrap();
    }
    // …then overwrite two of them, one early and one late in acceptance order.
    storage.report(trial, u64::from(POINTS), &[-1.0]).unwrap();
    storage.report(trial, 1, &[-2.0]).unwrap();

    let points = usize::from(POINTS);
    let frozen = storage.get_trial(trial).unwrap();
    assert_eq!(frozen.intermediates.len(), points, "a repeat grew");
    assert_eq!(
        frozen.intermediates[0],
        Intermediate {
            step: u64::from(POINTS),
            values: vec![-1.0],
        }
    );
    assert_eq!(
        frozen.intermediates[points - 1],
        Intermediate {
            step: 1,
            values: vec![-2.0],
        },
        "an overwrite must not move a report"
    );

    let conn = storage.lock().unwrap();
    let (rows, max_ord): (i64, i64) = conn
        .query_row(
            "SELECT count(*), max(ord) FROM trial_report WHERE trial = ?1",
            [encode::to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(rows, i64::from(POINTS));
    assert_eq!(max_ord, rows - 1, "ordinals must stay dense");
}

// =========================================================================
// the in-memory handle
// =========================================================================

#[test]
fn an_in_memory_database_reports_its_journal_mode_honestly() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    assert_eq!(storage.journal_mode().unwrap(), "memory");
    assert_eq!(storage.path(), None);
}

#[test]
fn options_are_honoured() {
    let clock = Arc::new(ManualClock::new(1_234));
    let storage = SqliteStorage::try_new_in_memory_with_options(
        SqliteOptions::new()
            .worker(WorkerId::new(9))
            .clock(Arc::<ManualClock>::clone(&clock))
            .busy_timeout_millis(250),
    )
    .unwrap();
    assert_eq!(storage.worker(), WorkerId::new(9));

    let study = storage.create_study(StudyConfig::new("clocked")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    assert_eq!(trial.created_at_millis, 1_234);

    clock.advance(66);
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Failed)
        .unwrap();
    let frozen = storage.get_trial(trial.id).unwrap();
    assert_eq!(frozen.finished_at_millis, Some(1_300));
    assert_eq!(frozen.worker, Some(WorkerId::new(9)));
}

/// A fresh directory, removed when the returned guard drops, and the database
/// path inside it.
fn lifecycle_temp_path(tag: &str) -> (TempDir, PathBuf) {
    let dir = TempDir::new(&format!("sqlite-lifecycle-{tag}"));
    let path = dir.join("study.db");
    (dir, path)
}

fn sqlite_sidecar_path(path: &Path, suffix: &str) -> PathBuf {
    PathBuf::from(format!("{}-{suffix}", path.display()))
}

fn sqlite_directory_entries(path: &Path) -> Vec<OsString> {
    let mut entries: Vec<_> = fs::read_dir(path)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    entries.sort();
    entries
}

fn sqlite_table_dump(storage: &SqliteStorage) -> Vec<(String, Vec<Vec<Value>>)> {
    let conn = storage.lock().unwrap();
    let table_names: Vec<String> = conn
        .prepare(
            "SELECT name FROM sqlite_schema
             WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
             ORDER BY name",
        )
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .map(|row| row.unwrap())
        .collect();

    table_names
        .into_iter()
        .map(|name| {
            let quoted = format!("\"{}\"", name.replace('"', "\"\""));
            let mut statement = conn.prepare(&format!("SELECT * FROM {quoted}")).unwrap();
            let columns = statement.column_count();
            let mut rows: Vec<Vec<Value>> = statement
                .query_map([], |row| {
                    (0..columns)
                        .map(|index| row.get(index))
                        .collect::<rusqlite::Result<Vec<Value>>>()
                })
                .unwrap()
                .map(|row| row.unwrap())
                .collect();
            rows.sort_by_key(|row| format!("{row:?}"));
            (name, rows)
        })
        .collect()
}

fn sqlite_reservation(
    storage: &SqliteStorage,
    study: StudyId,
    max_trials: u64,
) -> TrialReservation {
    match storage
        .trial_lifecycle()
        .unwrap()
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(max_trials)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("SQLite reservation unexpectedly exhausted"),
    }
}

#[test]
fn trial_counter_matches_cardinality_for_mixed_creation_and_terminal_states() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("cardinality"))
        .unwrap();
    let other = storage
        .create_study(StudyConfig::new("cardinality-other"))
        .unwrap();
    storage.create_trial(other, None).unwrap();
    for index in 0..12_u64 {
        if index % 2 == 0 {
            let raw = storage.create_trial(study, None).unwrap();
            assert_eq!(raw.number.get(), index);
            storage
                .try_transition(raw.id, TrialState::Waiting, TrialState::Running)
                .unwrap();
            storage
                .try_transition(raw.id, TrialState::Running, TrialState::Failed)
                .unwrap();
        } else {
            let reserved = sqlite_reservation(&storage, study, 12);
            let token = sqlite_claim(&storage, reserved);
            storage
                .trial_lifecycle()
                .unwrap()
                .terminal_with_intent(
                    TerminalRequest::new(token, TerminalOutcome::Failed("test".into())),
                    FinalizationIntent::new(),
                )
                .unwrap();
        }
        storage
            .read(|tx| {
                let row = super::study_row(tx, study)?;
                let count: i64 = tx
                    .query_row(
                        "SELECT count(*) FROM trial WHERE study = ?1",
                        [encode::to_i64(study.get())],
                        |row| row.get(0),
                    )
                    .unwrap();
                assert_eq!(row.next_number, index + 1);
                assert_eq!(row.next_number, encode::to_u64(count));
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(
        storage
            .trial_lifecycle()
            .unwrap()
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(12)),)
            .unwrap(),
        ReservationOutcome::Exhausted
    );
    // Terminal failures still consume durable budget. A larger budget admits
    // exactly the next contiguous trial, with the other study excluded.
    let next = sqlite_reservation(&storage, study, 13);
    assert_eq!(storage.get_trial(next.trial_id()).unwrap().number.get(), 12);
}

fn sqlite_claim(storage: &SqliteStorage, reservation: TrialReservation) -> TrialOwnerToken {
    storage
        .trial_lifecycle()
        .unwrap()
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(7),
            10,
        ))
        .unwrap()
}

fn sqlite_seed_seams(storage: &SqliteStorage, study: StudyId) {
    storage
        .put_state(
            Scope::Sampler(study),
            StateBlob::new("sampler", 1, serde_json::json!({"generation": 1})),
        )
        .unwrap();
    storage
        .put_state(
            Scope::Scheduler(study),
            StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1})),
        )
        .unwrap();
}

fn preserve_sqlite_on_incompatible<T>(
    storage: &SqliteStorage,
    operation: impl FnOnce(&SqliteStorage) -> error::Result<T>,
) {
    let before = sqlite_table_dump(storage);
    let result = operation(storage);
    match result {
        Err(Error::Incompatible { .. }) => {}
        Err(error) => panic!("expected incompatible rejection, got {error:?}"),
        Ok(_) => panic!("incompatible lifecycle request unexpectedly succeeded"),
    }
    assert_eq!(
        sqlite_table_dump(storage),
        before,
        "rejected lifecycle request changed SQLite rows or blobs"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one durable SQLite matrix covers every state-bearing lifecycle rejection"
)]
fn incompatible_lifecycle_requests_preserve_sqlite_rows_and_blobs() {
    {
        let storage = SqliteStorage::try_new_in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new("sqlite-claim-durable"))
            .unwrap();
        let seed = storage.create_trial(study, None).unwrap();
        let predicted = TrialId::new(seed.id.get() + 1);
        let scope = checkpoint::checkpoint_scope(study, predicted);
        storage
            .put_state(
                scope.clone(),
                StateBlob::new("checkpoint", 1, serde_json::json!({"refs": {}})),
            )
            .unwrap();
        let reservation = sqlite_reservation(&storage, study, 2);
        assert_eq!(reservation.trial_id(), predicted);
        preserve_sqlite_on_incompatible(&storage, |storage| {
            storage.trial_lifecycle().unwrap().claim(
                ClaimRequest::new(ClaimTarget::Reservation(reservation), WorkerId::new(7), 10)
                    .with_state(
                        scope,
                        StateBlob::new("other-checkpoint", 1, serde_json::json!({})),
                    ),
            )
        });
    }

    {
        let storage = SqliteStorage::try_new_in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new("sqlite-fenced-durable"))
            .unwrap();
        sqlite_seed_seams(&storage, study);
        let token = sqlite_claim(&storage, sqlite_reservation(&storage, study, 1));
        preserve_sqlite_on_incompatible(&storage, |storage| {
            storage
                .trial_lifecycle()
                .unwrap()
                .fenced_mutate(FencedMutationRequest::new(
                    token,
                    FencedMutation::PauseWithState {
                        sampler_state: Some(StateBlob::new(
                            "other-sampler",
                            1,
                            serde_json::json!({}),
                        )),
                        scheduler_state: Some(StateBlob::new(
                            "scheduler",
                            2,
                            serde_json::json!({}),
                        )),
                    },
                ))
        });
    }

    {
        let storage = SqliteStorage::try_new_in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new("sqlite-terminal-durable"))
            .unwrap();
        sqlite_seed_seams(&storage, study);
        let token = sqlite_claim(&storage, sqlite_reservation(&storage, study, 1));
        preserve_sqlite_on_incompatible(&storage, |storage| {
            storage.trial_lifecycle().unwrap().terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
                FinalizationIntent::new().with_sampler_state(StateBlob::new(
                    "other-sampler",
                    1,
                    serde_json::json!({}),
                )),
            )
        });
    }

    {
        let storage = SqliteStorage::try_new_in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new("sqlite-stale-durable"))
            .unwrap();
        sqlite_seed_seams(&storage, study);
        let reservation = sqlite_reservation(&storage, study, 1);
        let token = sqlite_claim(&storage, reservation);
        let observation = storage
            .trial_lifecycle()
            .unwrap()
            .observe(token.trial_id())
            .unwrap();
        preserve_sqlite_on_incompatible(&storage, |storage| {
            storage.trial_lifecycle().unwrap().fail_stale(
                FailStaleRequest::new(observation, 100, 1, "stale").with_intent(
                    FinalizationIntent::new().with_scheduler_state(StateBlob::new(
                        "other-scheduler",
                        1,
                        serde_json::json!({}),
                    )),
                ),
            )
        });
    }

    {
        let storage = SqliteStorage::try_new_in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new("sqlite-advance-durable"))
            .unwrap();
        sqlite_seed_seams(&storage, study);
        let token = sqlite_claim(&storage, sqlite_reservation(&storage, study, 1));
        let key = storage
            .trial_lifecycle()
            .unwrap()
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
                FinalizationIntent::new()
                    .with_sampler_state(StateBlob::new(
                        "sampler",
                        1,
                        serde_json::json!({"generation": 1}),
                    ))
                    .with_scheduler_state(StateBlob::new(
                        "scheduler",
                        1,
                        serde_json::json!({"rung": 1}),
                    )),
            )
            .unwrap();
        preserve_sqlite_on_incompatible(&storage, |storage| {
            storage.trial_lifecycle().unwrap().advance_outbox(
                OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
                    .with_sampler_state(StateBlob::new("other-sampler", 1, serde_json::json!({}))),
            )
        });
    }

    {
        let storage = SqliteStorage::try_new_in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new("sqlite-replacement-durable"))
            .unwrap();
        let reservation = sqlite_reservation(&storage, study, 2);
        let trial = reservation.trial_id();
        let token = sqlite_claim(&storage, reservation);
        let effect = OutboxEffectIntent::new_with_replacement(
            1,
            ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
        );
        let key = storage
            .trial_lifecycle()
            .unwrap()
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Failed("retry".into())),
                FinalizationIntent::new().with_effect(effect.clone()),
            )
            .unwrap();
        let scope = storage::replacement_scope(study, TrialId::new(trial.get() + 1));
        storage
            .put_state(
                scope,
                StateBlob::new("other-replacement", 1, serde_json::json!({})),
            )
            .unwrap();
        preserve_sqlite_on_incompatible(&storage, |storage| {
            storage
                .trial_lifecycle()
                .unwrap()
                .create_replacement(effect.key(key))
        });
    }

    {
        let storage = SqliteStorage::try_new_in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new("sqlite-finalized-durable"))
            .unwrap();
        let reservation = sqlite_reservation(&storage, study, 1);
        let trial = reservation.trial_id();
        let token = sqlite_claim(&storage, reservation);
        storage
            .trial_lifecycle()
            .unwrap()
            .terminal(TerminalRequest::new(
                token,
                TerminalOutcome::Complete(vec![0.5]),
            ))
            .unwrap();
        let scope = Scope::Trial(trial);
        storage
            .trial_lifecycle()
            .unwrap()
            .put_finalized_state(FinalizedStateRequest::new(
                trial,
                scope.clone(),
                StateBlob::new("fan", 1, serde_json::json!({"held_out": []})),
            ))
            .unwrap();
        preserve_sqlite_on_incompatible(&storage, |storage| {
            storage
                .trial_lifecycle()
                .unwrap()
                .put_finalized_state(FinalizedStateRequest::new(
                    trial,
                    scope,
                    StateBlob::new("other-fan", 1, serde_json::json!({})),
                ))
        });
    }
}

#[derive(Clone, Copy)]
enum HostileStateSlot {
    Sampler,
    Scheduler,
}

#[derive(Clone, Copy)]
enum HostileStateMismatch {
    WrongKind,
    Older,
    Newer,
}

const HOSTILE_STATE_MISMATCHES: [HostileStateMismatch; 3] = [
    HostileStateMismatch::WrongKind,
    HostileStateMismatch::Older,
    HostileStateMismatch::Newer,
];

fn sqlite_hostile_state(slot: HostileStateSlot, mismatch: HostileStateMismatch) -> StateBlob {
    let (kind, data) = match slot {
        HostileStateSlot::Sampler => ("sampler", serde_json::json!({"generation": 2})),
        HostileStateSlot::Scheduler => ("scheduler", serde_json::json!({"rung": 2})),
    };
    match mismatch {
        HostileStateMismatch::WrongKind => StateBlob::new(format!("foreign-{kind}"), 1, data),
        HostileStateMismatch::Older => StateBlob::new(kind, 0, data),
        HostileStateMismatch::Newer => StateBlob::new(kind, 2, data),
    }
}

fn sqlite_advance_to_hostile_phase(
    storage: &SqliteStorage,
    key: OutboxKey,
    phase: OutboxPhase,
    sampler: &StateBlob,
    scheduler: &StateBlob,
) {
    if phase >= OutboxPhase::Sampler {
        assert_eq!(
            storage
                .trial_lifecycle()
                .unwrap()
                .advance_outbox(
                    OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
                        .with_sampler_state(sampler.clone())
                        .with_scheduler_state(scheduler.clone()),
                )
                .unwrap(),
            OutboxPhase::Sampler
        );
    }
    if phase >= OutboxPhase::Scheduler {
        assert_eq!(
            storage
                .trial_lifecycle()
                .unwrap()
                .advance_outbox(
                    OutboxAdvanceRequest::new(key, OutboxPhase::Sampler)
                        .with_sampler_state(sampler.clone()),
                )
                .unwrap(),
            OutboxPhase::Scheduler
        );
    }
}

fn sqlite_hostile_pause_case(slot: HostileStateSlot, mismatch: HostileStateMismatch) {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-matrix-pause"))
        .unwrap();
    sqlite_seed_seams(&storage, study);
    let token = sqlite_claim(&storage, sqlite_reservation(&storage, study, 1));
    let hostile = sqlite_hostile_state(slot, mismatch);
    let request = match slot {
        HostileStateSlot::Sampler => FencedMutationRequest::new(
            token,
            FencedMutation::PauseWithState {
                sampler_state: Some(hostile),
                scheduler_state: None,
            },
        ),
        HostileStateSlot::Scheduler => FencedMutationRequest::new(
            token,
            FencedMutation::PauseWithState {
                sampler_state: None,
                scheduler_state: Some(hostile),
            },
        ),
    };
    preserve_sqlite_on_incompatible(&storage, |storage| {
        storage.trial_lifecycle().unwrap().fenced_mutate(request)
    });
}

fn sqlite_hostile_outbox_case(
    phase: OutboxPhase,
    slot: HostileStateSlot,
    mismatch: HostileStateMismatch,
) {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-matrix-outbox"))
        .unwrap();
    sqlite_seed_seams(&storage, study);
    let reservation = sqlite_reservation(&storage, study, 2);
    let trial = reservation.trial_id();
    let token = sqlite_claim(&storage, reservation);
    let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 1}));
    let scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1}));
    let effect = OutboxEffectIntent::new_with_replacement(
        7,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
    );
    let key = storage
        .trial_lifecycle()
        .unwrap()
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
            FinalizationIntent::new()
                .with_sampler_state(sampler.clone())
                .with_scheduler_state(scheduler.clone())
                .with_effect(effect),
        )
        .unwrap();
    sqlite_advance_to_hostile_phase(&storage, key, phase, &sampler, &scheduler);
    let hostile = sqlite_hostile_state(slot, mismatch);
    let request = match (phase, slot) {
        (OutboxPhase::Initial, HostileStateSlot::Sampler) => OutboxAdvanceRequest::new(key, phase)
            .with_sampler_state(hostile)
            .with_scheduler_state(scheduler),
        (OutboxPhase::Initial, HostileStateSlot::Scheduler) => {
            OutboxAdvanceRequest::new(key, phase)
                .with_sampler_state(sampler)
                .with_scheduler_state(hostile)
        }
        (OutboxPhase::Sampler, HostileStateSlot::Sampler) => {
            OutboxAdvanceRequest::new(key, phase).with_sampler_state(hostile)
        }
        (OutboxPhase::Scheduler, HostileStateSlot::Scheduler) => {
            OutboxAdvanceRequest::new(key, phase).with_scheduler_state(hostile)
        }
        _ => panic!("invalid hostile outbox matrix case"),
    };
    preserve_sqlite_on_incompatible(&storage, |storage| {
        storage.trial_lifecycle().unwrap().advance_outbox(request)
    });
}

#[test]
fn hostile_pause_and_outbox_matrix_preserves_sqlite_rows() {
    for slot in [HostileStateSlot::Sampler, HostileStateSlot::Scheduler] {
        for mismatch in HOSTILE_STATE_MISMATCHES {
            sqlite_hostile_pause_case(slot, mismatch);
        }
    }
    for (phase, slot) in [
        (OutboxPhase::Initial, HostileStateSlot::Sampler),
        (OutboxPhase::Initial, HostileStateSlot::Scheduler),
        (OutboxPhase::Sampler, HostileStateSlot::Sampler),
        (OutboxPhase::Scheduler, HostileStateSlot::Scheduler),
    ] {
        for mismatch in HOSTILE_STATE_MISMATCHES {
            sqlite_hostile_outbox_case(phase, slot, mismatch);
        }
    }
}

#[test]
fn malformed_complete_outbox_payload_does_not_mutate_sqlite_rows() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-malformed-outbox"))
        .unwrap();
    let reservation = sqlite_reservation(&storage, study, 1);
    let token = sqlite_claim(&storage, reservation);
    let terminal = storage
        .trial_lifecycle()
        .unwrap()
        .terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![0.5]),
        ));
    terminal.unwrap();
    let key = OutboxKey::from_token(token);
    {
        let conn = storage.lock().unwrap();
        let malformed = serde_json::to_string(&TerminalOutcome::Complete(Vec::new())).unwrap();
        conn.execute("UPDATE outbox SET terminal = ?1", [malformed])
            .unwrap();
    }
    let before = sqlite_table_dump(&storage);
    let result = storage
        .trial_lifecycle()
        .unwrap()
        .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial));
    assert!(matches!(result, Err(Error::Conflict(_))));
    assert_eq!(sqlite_table_dump(&storage), before);
}

#[test]
fn newly_discovered_effect_keeps_sqlite_outbox_pending() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-new-effect"))
        .unwrap();
    let reservation = sqlite_reservation(&storage, study, 2);
    let trial = reservation.trial_id();
    let token = sqlite_claim(&storage, reservation);
    let key = storage
        .trial_lifecycle()
        .unwrap()
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("retry".into())),
            FinalizationIntent::default(),
        )
        .unwrap();
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
    ] {
        assert_eq!(
            storage
                .trial_lifecycle()
                .unwrap()
                .advance_outbox(OutboxAdvanceRequest::new(key, phase))
                .unwrap(),
            phase.next().unwrap()
        );
    }
    let effect = OutboxEffectIntent::new_with_replacement(
        1,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
    );
    assert_eq!(
        storage
            .trial_lifecycle()
            .unwrap()
            .advance_outbox(
                OutboxAdvanceRequest::new(key, OutboxPhase::Effects).with_effect(effect.clone()),
            )
            .unwrap(),
        OutboxPhase::Effects
    );
    let record = storage
        .trial_lifecycle()
        .unwrap()
        .get_outbox(key)
        .unwrap()
        .unwrap();
    assert_eq!(record.phase, OutboxPhase::Effects);
    assert_eq!(record.intent.effects, vec![effect]);
    assert_eq!(record.completed_effects, [] as [OutboxEffectKey; 0]);
}

#[test]
fn fail_stale_trusts_caller_timing_proof_and_uses_sqlite_finish_time() {
    let clock = Arc::new(ManualClock::new(777));
    let storage =
        SqliteStorage::try_new_in_memory_with_options(SqliteOptions::new().clock(clock)).unwrap();
    let study = storage
        .create_study(StudyConfig::new("caller-proof"))
        .unwrap();
    let reservation = match storage
        .trial_lifecycle()
        .unwrap()
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("the caller-proof reservation must be created"),
    };
    let token = storage
        .trial_lifecycle()
        .unwrap()
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(41),
            10,
        ))
        .unwrap();
    let observation = storage
        .trial_lifecycle()
        .unwrap()
        .observe(reservation.trial_id())
        .unwrap();

    // These values would fail the old owner-clock age comparison. They are
    // proof metadata from the sweeper, not a second clock SQLite may compare.
    assert!(
        storage
            .trial_lifecycle()
            .unwrap()
            .fail_stale(FailStaleRequest::new(
                observation,
                0,
                u64::MAX,
                "caller proved the lease unchanged",
            ))
            .unwrap()
    );
    let frozen = storage.get_trial(token.trial_id()).unwrap();
    assert_eq!(frozen.state, TrialState::Failed);
    assert_eq!(frozen.finished_at_millis, Some(777));
}

#[test]
fn outbox_and_replacement_identity_include_worker() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("triple-outbox-key"))
        .unwrap();
    let reservation = match storage
        .trial_lifecycle()
        .unwrap()
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(2)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("the outbox reservation must be created"),
    };
    let token = storage
        .trial_lifecycle()
        .unwrap()
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(11),
            10,
        ))
        .unwrap();
    storage
        .trial_lifecycle()
        .unwrap()
        .terminal(TerminalRequest::new(token, TerminalOutcome::Pruned(None)))
        .unwrap();
    let first_key = OutboxKey::from_token(token);
    let second_key = OutboxKey::new(first_key.trial_id(), WorkerId::new(22), first_key.epoch());
    let replacement = storage.create_trial(study, None).unwrap().id;

    let payload: (String, String, String) = {
        let conn = storage.lock().unwrap();
        conn.query_row(
            "SELECT terminal, intent, completed_effects
             FROM outbox WHERE trial = ?1 AND worker = ?2 AND epoch = ?3",
            rusqlite::params![
                encode::to_i64(first_key.trial_id().get()),
                encode::to_i64(first_key.worker().get()),
                encode::to_i64(first_key.epoch()),
            ],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap()
    };
    {
        let conn = storage.lock().unwrap();
        conn.execute(
            "INSERT INTO outbox
                (trial, worker, epoch, phase, terminal, intent, completed_effects)
             VALUES (?1, ?2, ?3, 'initial', ?4, ?5, ?6)",
            rusqlite::params![
                encode::to_i64(second_key.trial_id().get()),
                encode::to_i64(second_key.worker().get()),
                encode::to_i64(second_key.epoch()),
                payload.0,
                payload.1,
                payload.2,
            ],
        )
        .unwrap();
        for key in [first_key, second_key] {
            conn.execute(
                "INSERT INTO outbox_replacement
                    (trial, worker, epoch, effect, replacement_trial)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                rusqlite::params![
                    encode::to_i64(key.trial_id().get()),
                    encode::to_i64(key.worker().get()),
                    encode::to_i64(key.epoch()),
                    7_i64,
                    encode::to_i64(replacement.get()),
                ],
            )
            .unwrap();
        }
    }

    assert_eq!(
        storage
            .trial_lifecycle()
            .unwrap()
            .get_outbox(first_key)
            .unwrap()
            .unwrap()
            .key,
        first_key
    );
    assert_eq!(
        storage
            .trial_lifecycle()
            .unwrap()
            .get_outbox(second_key)
            .unwrap()
            .unwrap()
            .key,
        second_key
    );
    let records = storage.trial_lifecycle().unwrap().list_outbox().unwrap();
    assert_eq!(
        records.iter().map(|record| record.key).collect::<Vec<_>>(),
        vec![first_key, second_key]
    );
    let replacement_rows: i64 = storage
        .lock()
        .unwrap()
        .query_row("SELECT count(*) FROM outbox_replacement", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(replacement_rows, 2);
}

fn install_v5_outbox_tables(storage: &SqliteStorage) {
    let conn = storage.lock().unwrap();
    conn.execute_batch(
        "DROP TABLE outbox_replacement;
         DROP TABLE outbox;
         CREATE TABLE outbox (
             trial             INTEGER NOT NULL REFERENCES trial(id),
             epoch             INTEGER NOT NULL,
             phase             TEXT    NOT NULL,
             terminal          TEXT    NOT NULL,
             intent            TEXT    NOT NULL,
             completed_effects TEXT    NOT NULL,
             worker            INTEGER,
             PRIMARY KEY (trial, epoch)
         ) STRICT;
         CREATE TABLE outbox_replacement (
             trial             INTEGER NOT NULL,
             epoch             INTEGER NOT NULL,
             effect            INTEGER NOT NULL,
             replacement_trial INTEGER NOT NULL REFERENCES trial(id),
             PRIMARY KEY (trial, epoch, effect),
             FOREIGN KEY (trial, epoch) REFERENCES outbox(trial, epoch)
         ) STRICT;
         CREATE INDEX outbox_by_phase ON outbox (phase, trial, epoch);
         UPDATE atune_meta SET value = '5' WHERE key = 'schema_version';
         PRAGMA user_version = 5;",
    )
    .unwrap();
}

fn insert_legacy_outbox(
    storage: &SqliteStorage,
    trial: TrialId,
    epoch: u64,
    worker: Option<WorkerId>,
) {
    let conn = storage.lock().unwrap();
    conn.execute(
        "INSERT INTO outbox
            (trial, epoch, phase, terminal, intent, completed_effects, worker)
         VALUES (?1, ?2, 'initial', 'pruned',
                 '{\"sampler_state\":null,\"scheduler_state\":null,\"effects\":[]}',
                 '[]', ?3)",
        rusqlite::params![
            encode::to_i64(trial.get()),
            encode::to_i64(epoch),
            worker.map(|worker| encode::to_i64(worker.get())),
        ],
    )
    .unwrap();
}

fn insert_v5_completed_outbox(
    storage: &SqliteStorage,
    trial: TrialId,
    worker: WorkerId,
    epoch: u64,
    intent: &FinalizationIntent,
    effect_id: u32,
) {
    let completed = serde_json::json!([{
        "outbox": {
            "trial": trial,
            "epoch": epoch,
        },
        "effect": effect_id,
    }]);
    storage
        .lock()
        .unwrap()
        .execute(
            "INSERT INTO outbox
                (trial, epoch, phase, terminal, intent, completed_effects, worker)
             VALUES (?1, ?2, 'effects', ?3, ?4, ?5, ?6)",
            rusqlite::params![
                encode::to_i64(trial.get()),
                encode::to_i64(epoch),
                serde_json::to_string(&TerminalOutcome::Pruned(None)).unwrap(),
                serde_json::to_string(intent).unwrap(),
                serde_json::to_string(&completed).unwrap(),
                encode::to_i64(worker.get()),
            ],
        )
        .unwrap();
}

#[test]
fn v5_migration_preserves_explicit_owner_and_resolves_replacement_once() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("explicit-legacy-owner"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    let replacement = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);
    {
        let conn = storage.lock().unwrap();
        // The mutable current trial owner deliberately disagrees with the
        // explicit legacy outbox owner. Migration must preserve the latter.
        conn.execute(
            "UPDATE trial SET worker = ?1 WHERE id = ?2",
            rusqlite::params![99_i64, encode::to_i64(trial.get())],
        )
        .unwrap();
    }
    insert_legacy_outbox(&storage, trial, 4, Some(WorkerId::new(7)));
    {
        let conn = storage.lock().unwrap();
        conn.execute(
            "INSERT INTO outbox_replacement
                (trial, epoch, effect, replacement_trial)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                encode::to_i64(trial.get()),
                4_i64,
                3_i64,
                encode::to_i64(replacement.get()),
            ],
        )
        .unwrap();
    }

    {
        let mut conn = storage.lock().unwrap();
        super::schema::migrate(&mut conn).unwrap();
    }
    let (outbox_worker, replacement_worker): (i64, i64) = {
        let conn = storage.lock().unwrap();
        (
            conn.query_row(
                "SELECT worker FROM outbox WHERE trial = ?1 AND epoch = ?2",
                rusqlite::params![encode::to_i64(trial.get()), 4_i64],
                |row| row.get(0),
            )
            .unwrap(),
            conn.query_row(
                "SELECT worker FROM outbox_replacement
                 WHERE trial = ?1 AND epoch = ?2 AND effect = ?3",
                rusqlite::params![encode::to_i64(trial.get()), 4_i64, 3_i64],
                |row| row.get(0),
            )
            .unwrap(),
        )
    };
    assert_eq!(outbox_worker, 7);
    assert_eq!(replacement_worker, 7);
}

#[test]
fn v5_migration_normalizes_completed_replacement_owner_and_recovery_finishes() {
    let storage = Arc::new(SqliteStorage::try_new_in_memory().unwrap());
    let study = storage
        .create_study(StudyConfig::new("completed-legacy-effect"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    let replacement = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);

    let worker = WorkerId::new(7);
    let epoch = 4;
    let effect_id = 3;
    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
        effect_id,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
    ));
    let legacy_completed = serde_json::json!([{
        "outbox": {
            "trial": trial,
            "epoch": epoch,
        },
        "effect": effect_id,
    }]);
    {
        let conn = storage.lock().unwrap();
        conn.execute(
            "UPDATE trial SET state = 'pruned', finished_at_millis = 1 WHERE id = ?1",
            [encode::to_i64(trial.get())],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO outbox
                (trial, epoch, phase, terminal, intent, completed_effects, worker)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                encode::to_i64(trial.get()),
                encode::to_i64(epoch),
                "effects",
                serde_json::to_string(&TerminalOutcome::Pruned(None)).unwrap(),
                serde_json::to_string(&intent).unwrap(),
                serde_json::to_string(&legacy_completed).unwrap(),
                encode::to_i64(worker.get()),
            ],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO outbox_replacement
                (trial, epoch, effect, replacement_trial)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                encode::to_i64(trial.get()),
                encode::to_i64(epoch),
                i64::from(effect_id),
                encode::to_i64(replacement.get()),
            ],
        )
        .unwrap();
    }

    {
        let mut conn = storage.lock().unwrap();
        super::schema::migrate(&mut conn).unwrap();
    }

    let key = OutboxKey::new(trial, worker, epoch);
    let effect_key = OutboxEffectKey::new(key, effect_id);
    let lifecycle = storage.trial_lifecycle().unwrap();
    let migrated = lifecycle.get_outbox(key).unwrap().unwrap();
    assert_eq!(migrated.intent.effects[0].id(), effect_id);
    assert_eq!(migrated.completed_effects, vec![effect_key]);
    let migrated_completed: String = storage
        .lock()
        .unwrap()
        .query_row(
            "SELECT completed_effects FROM outbox
             WHERE trial = ?1 AND worker = ?2 AND epoch = ?3",
            rusqlite::params![
                encode::to_i64(trial.get()),
                encode::to_i64(worker.get()),
                encode::to_i64(epoch)
            ],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        migrated_completed,
        serde_json::to_string(&vec![effect_key]).unwrap()
    );
    assert_eq!(
        lifecycle.create_replacement(effect_key).unwrap(),
        ReplacementOutcome::AlreadyCreated(TrialReservation::new(replacement,))
    );

    let trials_before_recovery: i64 = storage
        .lock()
        .unwrap()
        .query_row(
            "SELECT count(*) FROM trial WHERE study = ?1",
            [encode::to_i64(study.get())],
            |row| row.get(0),
        )
        .unwrap();
    let loaded = StudyBuilder::new()
        .storage(Arc::<SqliteStorage>::clone(&storage))
        .load(study)
        .unwrap();
    assert_eq!(
        lifecycle.get_outbox(key).unwrap().unwrap().phase,
        OutboxPhase::Done
    );
    assert_eq!(
        lifecycle.create_replacement(effect_key).unwrap(),
        ReplacementOutcome::AlreadyCreated(TrialReservation::new(replacement,))
    );
    assert_eq!(
        loaded.trial_count().unwrap(),
        usize::try_from(trials_before_recovery).unwrap()
    );
}

#[test]
fn v5_migration_rejects_completed_replacement_without_legacy_ledger_row() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("missing-completed-replacement-ledger"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);

    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
        3,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
    ));
    insert_v5_completed_outbox(&storage, trial, WorkerId::new(7), 4, &intent, 3);

    let error = {
        let mut conn = storage.lock().unwrap();
        super::schema::migrate(&mut conn).unwrap_err()
    };
    let message = error.to_string();
    assert!(
        message.contains(
            "completed replacement effect 3 has no matching legacy outbox_replacement row"
        ),
        "{message}"
    );
    let conn = storage.lock().unwrap();
    assert_eq!(super::schema::version_of(&conn).unwrap(), 5);
    assert_eq!(
        conn.query_row("SELECT count(*) FROM outbox", [], |row| row
            .get::<_, i64>(0))
            .unwrap(),
        1,
        "the failed migration must retain the V5 outbox row"
    );
}

#[test]
fn v5_migration_allows_completed_resume_without_replacement_ledger_row() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("completed-resume-without-ledger"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    let target = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);

    let worker = WorkerId::new(7);
    let intent =
        FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_resume(3, target));
    insert_v5_completed_outbox(&storage, trial, worker, 4, &intent, 3);

    {
        let mut conn = storage.lock().unwrap();
        super::schema::migrate(&mut conn).unwrap();
    }
    let key = OutboxKey::new(trial, worker, 4);
    assert_eq!(
        storage
            .trial_lifecycle()
            .unwrap()
            .get_outbox(key)
            .unwrap()
            .unwrap()
            .completed_effects,
        vec![OutboxEffectKey::new(key, 3)]
    );
    assert_eq!(
        storage
            .lock()
            .unwrap()
            .query_row("SELECT count(*) FROM outbox_replacement", [], |row| {
                row.get::<_, i64>(0)
            })
            .unwrap(),
        0
    );
}

#[test]
fn v5_migration_rejects_malformed_or_mismatched_completed_effect_keys() {
    for case in ["malformed", "worker", "trial", "epoch", "effect"] {
        let storage = SqliteStorage::try_new_in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new(format!("invalid-completed-{case}")))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        install_v5_outbox_tables(&storage);
        let intent =
            FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
                3,
                ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
            ));
        let completed = match case {
            "malformed" => "{not-json".to_owned(),
            "worker" => serde_json::json!([{
                "outbox": {"trial": trial, "worker": 8, "epoch": 4},
                "effect": 3,
            }])
            .to_string(),
            "trial" => serde_json::json!([{
                "outbox": {"trial": TrialId::new(trial.get() + 1), "epoch": 4},
                "effect": 3,
            }])
            .to_string(),
            "epoch" => serde_json::json!([{
                "outbox": {"trial": trial, "epoch": 5},
                "effect": 3,
            }])
            .to_string(),
            "effect" => serde_json::json!([{
                "outbox": {"trial": trial, "epoch": 4},
                "effect": 9,
            }])
            .to_string(),
            _ => unreachable!(),
        };
        {
            let conn = storage.lock().unwrap();
            conn.execute(
                "INSERT INTO outbox
                    (trial, epoch, phase, terminal, intent, completed_effects, worker)
                 VALUES (?1, 4, 'effects', ?2, ?3, ?4, 7)",
                rusqlite::params![
                    encode::to_i64(trial.get()),
                    serde_json::to_string(&TerminalOutcome::Pruned(None)).unwrap(),
                    serde_json::to_string(&intent).unwrap(),
                    completed,
                ],
            )
            .unwrap();
        }

        let error = {
            let mut conn = storage.lock().unwrap();
            super::schema::migrate(&mut conn).unwrap_err()
        };
        let message = error.to_string();
        assert!(message.contains("completed_effects"), "{case}: {message}");
        let conn = storage.lock().unwrap();
        assert_eq!(
            super::schema::version_of(&conn).unwrap(),
            5,
            "{case}: migration must roll back"
        );
    }
}

#[test]
fn v5_migration_rejects_missing_legacy_owner_even_with_current_trial_owner() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("missing-legacy-owner"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);
    {
        let conn = storage.lock().unwrap();
        conn.execute(
            "UPDATE trial SET worker = ?1 WHERE id = ?2",
            rusqlite::params![41_i64, encode::to_i64(trial.get())],
        )
        .unwrap();
    }
    insert_legacy_outbox(&storage, trial, 4, None);

    let error = {
        let mut conn = storage.lock().unwrap();
        super::schema::migrate(&mut conn).unwrap_err()
    };
    let message = error.to_string();
    assert!(
        message.contains("legacy_outbox_worker_is_present"),
        "{message}"
    );
    let conn = storage.lock().unwrap();
    assert_eq!(super::schema::version_of(&conn).unwrap(), 5);
}

#[test]
fn v5_migration_rejects_ambiguous_workerless_replacement_parent() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("ambiguous-legacy-owner"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    let replacement = storage.create_trial(study, None).unwrap().id;
    {
        let conn = storage.lock().unwrap();
        // This is a deliberately ambiguous legacy fixture: two explicit
        // owners share the old pair, while the replacement row stores no
        // worker with which to choose between them.
        conn.execute_batch(
            "DROP TABLE outbox_replacement;
             DROP TABLE outbox;
             CREATE TABLE outbox (
                 trial             INTEGER NOT NULL REFERENCES trial(id),
                 worker            INTEGER NOT NULL,
                 epoch             INTEGER NOT NULL,
                 phase             TEXT    NOT NULL,
                 terminal          TEXT    NOT NULL,
                 intent            TEXT    NOT NULL,
                 completed_effects TEXT    NOT NULL,
                 PRIMARY KEY (trial, worker, epoch)
             ) STRICT;
             CREATE TABLE outbox_replacement (
                 trial             INTEGER NOT NULL,
                 epoch             INTEGER NOT NULL,
                 effect            INTEGER NOT NULL,
                 replacement_trial INTEGER NOT NULL REFERENCES trial(id),
                 PRIMARY KEY (trial, epoch, effect)
             ) STRICT;
             CREATE INDEX outbox_by_phase ON outbox (phase, trial, worker, epoch);
             UPDATE atune_meta SET value = '5' WHERE key = 'schema_version';
             PRAGMA user_version = 5;",
        )
        .unwrap();
        for worker in [7_i64, 8_i64] {
            conn.execute(
                "INSERT INTO outbox
                    (trial, worker, epoch, phase, terminal, intent, completed_effects)
                 VALUES (?1, ?2, ?3, 'initial', 'pruned',
                         '{\"sampler_state\":null,\"scheduler_state\":null,\"effects\":[]}',
                         '[]')",
                rusqlite::params![encode::to_i64(trial.get()), worker, 4_i64],
            )
            .unwrap();
        }
        conn.execute(
            "INSERT INTO outbox_replacement
                (trial, epoch, effect, replacement_trial)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                encode::to_i64(trial.get()),
                4_i64,
                3_i64,
                encode::to_i64(replacement.get()),
            ],
        )
        .unwrap();
    }

    let error = {
        let mut conn = storage.lock().unwrap();
        super::schema::migrate(&mut conn).unwrap_err()
    };
    let message = error.to_string();
    assert!(
        message.contains("legacy_outbox_parent_is_unambiguous"),
        "{message}"
    );
    let conn = storage.lock().unwrap();
    assert_eq!(super::schema::version_of(&conn).unwrap(), 5);
}

#[test]
fn lifecycle_metadata_and_ownership_survive_reopen() {
    let (_dir, path) = lifecycle_temp_path("reopen");
    let (study, trial, token) = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(StudyConfig::new("lifecycle-reopen"))
            .unwrap();
        let reservation = storage
            .trial_lifecycle()
            .unwrap()
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
            .unwrap();
        let ReservationOutcome::Created(reservation) = reservation else {
            panic!("the lifecycle budget must admit the first trial");
        };
        let token = storage
            .trial_lifecycle()
            .unwrap()
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(17),
                10,
            ))
            .unwrap();
        storage
            .trial_lifecycle()
            .unwrap()
            .fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::Report {
                    step: 1,
                    values: vec![0.75],
                },
            ))
            .unwrap();
        (study, reservation.trial_id(), token)
    };

    let reopened = SqliteStorage::try_new(&path).unwrap();
    let observation = reopened.trial_lifecycle().unwrap().observe(trial).unwrap();
    assert_eq!(observation.owner(), Some(WorkerId::new(17)));
    assert_eq!(observation.epoch(), token.epoch());
    assert_eq!(observation.heartbeat_millis(), Some(10));
    assert_eq!(observation.heartbeat_seq(), 1);
    assert_eq!(
        reopened.get_trial(trial).unwrap().state,
        TrialState::Running
    );

    let renewed = reopened
        .trial_lifecycle()
        .unwrap()
        .renew(RenewRequest::new(token, 20))
        .unwrap();
    assert_eq!(renewed.heartbeat_seq(), 2);
    reopened
        .trial_lifecycle()
        .unwrap()
        .terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![0.75]),
        ))
        .unwrap();
    assert_eq!(reopened.get_trial(trial).unwrap().values, Some(vec![0.75]));
    assert_eq!(reopened.sync(study, Cursor::BEGIN).unwrap().deltas.len(), 1);

    let metadata: (Option<i64>, i64, i64) = {
        let conn = reopened.lock().unwrap();
        conn.query_row(
            "SELECT owner, epoch, heartbeat_seq FROM trial_lifecycle WHERE trial = ?1",
            [encode::to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap()
    };
    assert_eq!(metadata, (None, 1, 2));
    drop(reopened);
}

/// A lifecycle step reads the recorded distributions of the names it writes
/// and nothing else. An undecodable record for a name no step writes would
/// fail any step that still rescanned the study's whole parameter table.
#[test]
fn lifecycle_steps_read_only_the_distributions_they_write() {
    use atune_core::space::Distribution;
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("lifecycle-seen"))
        .unwrap();
    let unit = Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, None).unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let write = |name: &str, dist: &Distribution, value: ParamValue| {
        vec![ParamWrite {
            name: name.to_owned(),
            distribution: dist.clone(),
            value,
        }]
    };
    let first = lifecycle
        .claim(
            ClaimRequest::new(
                ClaimTarget::Reservation(sqlite_reservation(&storage, study, 8)),
                WorkerId::new(7),
                10,
            )
            .with_params(write("x", &unit, ParamValue::F64(0.25))),
        )
        .unwrap();
    storage
        .lock()
        .unwrap()
        .execute(
            "INSERT INTO study_param(study, name, dist) VALUES (?1, 'unrelated', 'not json')",
            [encode::to_i64(study.get())],
        )
        .unwrap();

    let fenced =
        |token, mutation| lifecycle.fenced_mutate(FencedMutationRequest::new(token, mutation));
    fenced(
        first,
        FencedMutation::Report {
            step: 1,
            values: vec![0.5],
        },
    )
    .unwrap();
    fenced(
        first,
        FencedMutation::WriteParams(write("y", &unit, ParamValue::F64(0.75))),
    )
    .unwrap();
    // Validation is unchanged: a recorded name still rejects an incompatible
    // write, through a fenced write and through a claim.
    let rejected = fenced(
        first,
        FencedMutation::WriteParams(write("x", &Distribution::Bool, ParamValue::Bool(true))),
    );
    assert!(
        matches!(&rejected, Err(Error::Incompatible { param, .. }) if param == "x"),
        "{rejected:?}"
    );
    lifecycle
        .terminal(TerminalRequest::new(
            first,
            TerminalOutcome::Complete(vec![0.5]),
        ))
        .unwrap();

    let reservation = sqlite_reservation(&storage, study, 8);
    let claim = |params| {
        lifecycle.claim(
            ClaimRequest::new(ClaimTarget::Reservation(reservation), WorkerId::new(7), 20)
                .with_params(params),
        )
    };
    let rejected = claim(write("y", &Distribution::Bool, ParamValue::Bool(false)));
    assert!(
        matches!(&rejected, Err(Error::Incompatible { param, .. }) if param == "y"),
        "{rejected:?}"
    );
    let second = claim(write("x", &unit, ParamValue::F64(0.5))).unwrap();
    // A step that does write the undecodable name still reports it.
    let corrupt = fenced(
        second,
        FencedMutation::WriteParams(write("unrelated", &unit, ParamValue::F64(0.5))),
    );
    assert!(
        matches!(&corrupt, Err(Error::Storage(message)) if message.contains("unrelated")),
        "{corrupt:?}"
    );

    let trial = storage.get_trial(first.trial_id()).unwrap();
    assert_eq!(trial.values, Some(vec![0.5]));
    assert_eq!(trial.params.get("y"), Some(&ParamValue::F64(0.75)));
}

#[test]
fn lifecycle_constraints_persist_arity_and_blob_across_reopen() {
    let (_dir, path) = lifecycle_temp_path("constraints");
    let (study, trial, scope, blob) = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(StudyConfig::new("lifecycle-constraints-reopen"))
            .unwrap();
        let reservation = match storage
            .trial_lifecycle()
            .unwrap()
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(2)))
            .unwrap()
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("the constraint reservation must be created"),
        };
        let trial = reservation.trial_id();
        let token = storage
            .trial_lifecycle()
            .unwrap()
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(31),
                100,
            ))
            .unwrap();
        let scope = pareto::constraint_scope(study, trial);
        let blob = StateBlob::encode(
            CONSTRAINT_BLOB_KIND,
            CONSTRAINT_BLOB_VERSION,
            &TrialConstraints::new(vec![0.0, 1.0]),
        )
        .unwrap();

        assert!(matches!(
            storage
                .trial_lifecycle()
                .unwrap()
                .fenced_mutate(FencedMutationRequest::new(
                    token,
                    FencedMutation::PutConstraints {
                        scope: Scope::Trial(trial),
                        blob: blob.clone(),
                        arity: 2,
                    },
                )),
            Err(Error::Conflict(_))
        ));
        assert!(matches!(
            storage
                .trial_lifecycle()
                .unwrap()
                .fenced_mutate(FencedMutationRequest::new(
                    token,
                    FencedMutation::PutState {
                        scope: scope.clone(),
                        blob: StateBlob::new("bypass", 1, serde_json::json!([0.0, 1.0])),
                    },
                )),
            Err(Error::Conflict(_))
        ));
        let arity: Option<i64> = storage
            .lock()
            .unwrap()
            .query_row(
                "SELECT constraint_arity FROM study_lifecycle WHERE study = ?1",
                [encode::to_i64(study.get())],
                |row| row.get(0),
            )
            .optional()
            .unwrap();
        assert_eq!(arity, None, "rejected writes must not lock the arity");

        storage
            .trial_lifecycle()
            .unwrap()
            .fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutConstraints {
                    scope: scope.clone(),
                    blob: blob.clone(),
                    arity: 2,
                },
            ))
            .unwrap();
        assert_eq!(storage.get_state(&scope).unwrap(), Some(blob.clone()));
        let arity: i64 = storage
            .lock()
            .unwrap()
            .query_row(
                "SELECT constraint_arity FROM study_lifecycle WHERE study = ?1",
                [encode::to_i64(study.get())],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(arity, 2);

        let conflicting_blob = StateBlob::encode(
            CONSTRAINT_BLOB_KIND,
            CONSTRAINT_BLOB_VERSION,
            &TrialConstraints::new(vec![9.0]),
        )
        .unwrap();
        assert!(matches!(
            storage
                .trial_lifecycle()
                .unwrap()
                .fenced_mutate(FencedMutationRequest::new(
                    token,
                    FencedMutation::PutConstraints {
                        scope: scope.clone(),
                        blob: conflicting_blob,
                        arity: 1,
                    },
                )),
            Err(Error::Conflict(_))
        ));
        assert_eq!(storage.get_state(&scope).unwrap(), Some(blob.clone()));
        (study, trial, scope, blob)
    };

    let reopened = SqliteStorage::try_new(&path).unwrap();
    let stored = reopened.get_state(&scope).unwrap().unwrap();
    assert_eq!(stored, blob);
    assert_eq!(
        stored.decode::<TrialConstraints>().unwrap().values,
        vec![0.0, 1.0]
    );
    let arity: i64 = reopened
        .lock()
        .unwrap()
        .query_row(
            "SELECT constraint_arity FROM study_lifecycle WHERE study = ?1",
            [encode::to_i64(study.get())],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(arity, 2);
    assert_eq!(
        reopened
            .trial_lifecycle()
            .unwrap()
            .observe(trial)
            .unwrap()
            .owner(),
        Some(WorkerId::new(31))
    );
    drop(reopened);
}

#[test]
fn lifecycle_budget_and_claim_races_use_separate_handles() {
    const HANDLES: usize = 8;
    const LIMIT: u64 = 5;

    let (_dir, path) = lifecycle_temp_path("race");
    let creator = SqliteStorage::try_new(&path).unwrap();
    let study = creator
        .create_study(StudyConfig::new("lifecycle-race"))
        .unwrap();
    drop(creator);

    let barrier = Arc::new(Barrier::new(HANDLES));
    let mut handles = Vec::new();
    for worker in 0..HANDLES as u64 {
        let path = path.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let storage = SqliteStorage::try_new_with_options(
                &path,
                SqliteOptions::new()
                    .worker(WorkerId::new(worker))
                    .busy_timeout_millis(30_000),
            )
            .unwrap();
            barrier.wait();
            match storage
                .trial_lifecycle()
                .unwrap()
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(LIMIT)))
                .unwrap()
            {
                ReservationOutcome::Exhausted => None,
                ReservationOutcome::Created(reservation) => {
                    let token = storage
                        .trial_lifecycle()
                        .unwrap()
                        .claim(ClaimRequest::new(
                            ClaimTarget::Reservation(reservation),
                            WorkerId::new(worker),
                            worker + 1,
                        ))
                        .unwrap();
                    Some((reservation.trial_id(), token))
                }
            }
        }));
    }

    let claimed = handles
        .into_iter()
        .filter_map(|handle| handle.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(claimed.len(), usize::try_from(LIMIT).unwrap());
    let storage = SqliteStorage::try_new(&path).unwrap();
    let mut numbers = claimed
        .iter()
        .map(|(trial, _)| storage.get_trial(*trial).unwrap().number.get())
        .collect::<Vec<_>>();
    numbers.sort_unstable();
    assert_eq!(numbers, (0..LIMIT).collect::<Vec<_>>());
    for (trial, token) in &claimed {
        let frozen = storage.get_trial(*trial).unwrap();
        assert_eq!(frozen.state, TrialState::Running);
        assert_eq!(frozen.worker, Some(token.worker()));
    }

    let race_study = storage
        .create_study(StudyConfig::new("lifecycle-claim-race"))
        .unwrap();
    let reservation = match storage
        .trial_lifecycle()
        .unwrap()
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(race_study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("the claim-race reservation must be created"),
    };
    let barrier = Arc::new(Barrier::new(2));
    let mut claimers = Vec::new();
    for worker in 100..102_u64 {
        let path = path.clone();
        let barrier = Arc::clone(&barrier);
        claimers.push(thread::spawn(move || {
            let storage = SqliteStorage::try_new_with_options(
                &path,
                SqliteOptions::new()
                    .worker(WorkerId::new(worker))
                    .busy_timeout_millis(30_000),
            )
            .unwrap();
            barrier.wait();
            storage.trial_lifecycle().unwrap().claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(worker),
                worker,
            ))
        }));
    }
    let outcomes = claimers
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(outcomes.iter().filter(|result| result.is_ok()).count(), 1);
    assert_eq!(
        outcomes
            .iter()
            .filter(|result| matches!(result, Err(Error::LeaseLost)))
            .count(),
        1
    );

    drop(storage);
}

fn pending_outbox(storage: &SqliteStorage, study: StudyId, worker: WorkerId) -> OutboxKey {
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("an unbounded reservation must be created"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            worker,
            1,
        ))
        .unwrap();
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.25])),
            FinalizationIntent::default(),
        )
        .unwrap()
}

#[test]
fn read_snapshot_is_atomic_hydrated_and_study_scoped() {
    let storage = Arc::new(SqliteStorage::try_new_in_memory().unwrap());
    let schema = SpaceSchema::try_new([ParamSpec::try_new(
        "lr",
        Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let policy_open = Open::new_with_log(1e-5..=1e-2).up();
    let policy = SpacePolicy::new()
        .insert("lr", policy_open.clone())
        .unwrap();
    let study = StudyBuilder::new()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .policy(policy)
        .create(StudyConfig::new("snapshot-primary").with_space(schema))
        .unwrap();
    let study_id = study.id();

    let trial = storage.create_trial(study_id, None).unwrap();
    assert!(
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    storage.set_values(trial.id, &[0.75]).unwrap();
    assert!(
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap()
    );

    let constraints = StateBlob::encode(
        CONSTRAINT_BLOB_KIND,
        CONSTRAINT_BLOB_VERSION,
        &TrialConstraints::new(vec![-1.0, 0.25]),
    )
    .unwrap();
    storage
        .put_state(
            pareto::constraint_scope(study_id, trial.id),
            constraints.clone(),
        )
        .unwrap();
    let fan = ReplicateFan::new(
        vec![ReplicateResult::new(0, 17, vec![0.75])],
        vec![ReplicateResult::new(0, 19, vec![0.5])],
    );
    let fan_blob = StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan).unwrap();
    storage
        .put_state(
            seed_protocol::fan_scope(study_id, trial.id),
            fan_blob.clone(),
        )
        .unwrap();

    let primary_outbox = pending_outbox(&storage, study_id, WorkerId::new(11));
    let other_study = storage
        .create_study(StudyConfig::new("snapshot-other"))
        .unwrap();
    let other_outbox = pending_outbox(&storage, other_study, WorkerId::new(12));

    let snapshot = storage
        .read_snapshot(
            &SnapshotRequest::new(study_id)
                .with_trial_state_kind(CONSTRAINT_BLOB_KIND)
                .with_trial_state_kind(FAN_BLOB_KIND)
                .with_named_prefix("atune.space_policy.")
                .with_outbox(),
        )
        .unwrap();
    assert_eq!(snapshot.consistency(), SnapshotConsistency::Atomic);
    assert!(
        snapshot
            .deltas()
            .iter()
            .any(|delta| delta.trial.id == trial.id)
    );
    let raw_trial = snapshot
        .deltas()
        .iter()
        .find(|delta| delta.trial.id == trial.id)
        .unwrap();
    assert_eq!(raw_trial.trial.constraints, [] as [f64; 0]);
    assert_eq!(raw_trial.trial.replicates, [] as [ReplicateResult; 0]);
    assert_eq!(
        snapshot.state(&pareto::constraint_scope(study_id, trial.id)),
        Some(&constraints)
    );
    assert_eq!(
        snapshot.state(&seed_protocol::fan_scope(study_id, trial.id)),
        Some(&fan_blob)
    );
    let policy_scope = Scope::Named(study_id, "atune.space_policy.lr".to_owned());
    assert!(snapshot.state(&policy_scope).is_some());
    assert_eq!(
        snapshot
            .outboxes()
            .iter()
            .map(|record| record.key)
            .collect::<Vec<_>>(),
        vec![primary_outbox]
    );
    assert_ne!(primary_outbox, other_outbox);

    let reader = StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, study_id).unwrap();
    assert_eq!(reader.consistency(), SnapshotConsistency::Atomic);
    let hydrated = reader
        .view()
        .all()
        .find(|candidate| candidate.id == trial.id)
        .unwrap();
    assert_eq!(hydrated.constraints, vec![-1.0, 0.25]);
    assert_eq!(hydrated.replicates, fan.tune);
    assert_eq!(reader.trial_fan(trial.id).unwrap(), Some(fan));
    assert_eq!(reader.policy_for("lr").unwrap(), Some(policy_open));
    let pending_finalizations = reader.pending_finalizations();
    let [pending_finalization] = pending_finalizations else {
        panic!("expected exactly one pending finalization");
    };
    assert_eq!(pending_finalization.key, primary_outbox);
    assert_eq!(pending_finalization.phase, OutboxPhase::Initial);
}

#[test]
fn sqlite_snapshot_batches_state_and_outbox_reads() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("snapshot-batching"))
        .unwrap();
    let scopes = (0..8)
        .map(|index| Scope::Named(study, format!("plugin.state.{index}")))
        .collect::<Vec<_>>();
    let blob = StateBlob::new("plugin", 1, serde_json::json!({"ok": true}));
    for scope in &scopes {
        storage.put_state(scope.clone(), blob.clone()).unwrap();
    }
    for worker in 0..3 {
        pending_outbox(&storage, study, WorkerId::new(worker));
    }

    let (snapshot, probe) = storage
        .read_snapshot_with_probe(
            &SnapshotRequest::new(study)
                .with_scopes(scopes.clone())
                .with_outbox(),
        )
        .unwrap();

    assert_eq!(snapshot.states().len(), scopes.len());
    assert_eq!(snapshot.outboxes().len(), 3);
    assert_eq!(
        probe.statements,
        [
            SnapshotStatement::StateBatch {
                scope_count: scopes.len(),
                bind_count: scopes.len() * 3,
            },
            SnapshotStatement::OutboxPayload,
        ]
    );
}

#[test]
fn sqlite_snapshot_chunks_large_state_requests() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("snapshot-state-chunks"))
        .unwrap();
    let scopes = (0..=super::snapshot::SNAPSHOT_STATE_SCOPES_PER_QUERY)
        .map(|index| Scope::Named(study, format!("plugin.state.{index}")))
        .collect::<Vec<_>>();
    let blob = StateBlob::new("plugin", 1, serde_json::json!({"ok": true}));
    for scope in &scopes {
        storage.put_state(scope.clone(), blob.clone()).unwrap();
    }

    let (snapshot, probe) = storage
        .read_snapshot_with_probe(&SnapshotRequest::new(study).with_scopes(scopes.clone()))
        .unwrap();

    assert_eq!(snapshot.states().len(), scopes.len());
    assert_eq!(
        probe.statements,
        [
            SnapshotStatement::StateBatch {
                scope_count: super::snapshot::SNAPSHOT_STATE_SCOPES_PER_QUERY,
                bind_count: super::snapshot::SNAPSHOT_STATE_SCOPES_PER_QUERY * 3,
            },
            SnapshotStatement::StateBatch {
                scope_count: 1,
                bind_count: 3,
            },
        ]
    );
}

#[test]
fn sqlite_snapshot_emits_structural_counts_once_per_read() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let capture = SnapshotMetricCapture(Arc::clone(&events));
    subscriber::with_default(capture.clone(), || {
        telemetry::record(Metric::SnapshotTrials, Outcome::Ok, 0, OperationId::NONE);
    });
    events.lock().expect("metric capture lock").clear();

    let storage = Arc::new(SqliteStorage::try_new_in_memory().unwrap());
    let study = storage
        .create_study(StudyConfig::new("sqlite-snapshot-metrics"))
        .unwrap();
    let first = storage.create_trial(study, None).unwrap();
    assert!(
        storage
            .try_transition(first.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    storage.set_values(first.id, &[0.0]).unwrap();
    assert!(
        storage
            .try_transition(first.id, TrialState::Running, TrialState::Complete)
            .unwrap()
    );
    let second = storage.create_trial(study, None).unwrap();
    assert!(
        storage
            .try_transition(second.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    storage.set_values(second.id, &[1.0]).unwrap();
    assert!(
        storage
            .try_transition(second.id, TrialState::Running, TrialState::Complete)
            .unwrap()
    );
    let fan = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 31, vec![0.5])]);
    storage
        .put_state(
            seed_protocol::fan_scope(study, first.id),
            StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan).unwrap(),
        )
        .unwrap();
    pending_outbox(&storage, study, WorkerId::new(7));

    subscriber::with_default(capture, || {
        StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, study).unwrap();
    });

    let events = events.lock().expect("metric capture lock").clone();
    assert_eq!(
        events,
        [
            SnapshotMetric {
                metric: "snapshot_trials".into(),
                outcome: "ok".into(),
                value: Some(3),
                operation: Some(0),
            },
            SnapshotMetric {
                metric: "snapshot_state_entries".into(),
                outcome: "ok".into(),
                value: Some(1),
                operation: Some(0),
            },
            SnapshotMetric {
                metric: "snapshot_pending_outbox".into(),
                outcome: "ok".into(),
                value: Some(1),
                operation: Some(0),
            },
        ]
    );
}

#[test]
fn sqlite_raw_snapshot_explicit_foreign_scopes_remain_verbatim() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("raw-target"))
        .unwrap();
    let foreign = storage
        .create_study(StudyConfig::new("raw-foreign"))
        .unwrap();
    let foreign_trial = storage.create_trial(foreign, None).unwrap().id;
    let scopes = [
        Scope::Study(foreign),
        Scope::Sampler(foreign),
        Scope::Scheduler(foreign),
        Scope::Trial(foreign_trial),
        Scope::Named(foreign, "plugin.state".to_owned()),
    ];
    let blob = StateBlob::new("plugin", 1, serde_json::json!({"foreign": true}));
    for scope in &scopes {
        storage.put_state(scope.clone(), blob.clone()).unwrap();
    }

    let snapshot = storage
        .read_snapshot(&SnapshotRequest::new(study).with_scopes(scopes.clone()))
        .unwrap();
    for scope in &scopes {
        assert_eq!(snapshot.state(scope), Some(&blob));
    }
}

#[test]
fn reader_refresh_observes_state_only_writes_without_advancing_cursor() {
    let storage = Arc::new(SqliteStorage::try_new_in_memory().unwrap());
    let study = StudyBuilder::new()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .create(StudyConfig::new("snapshot-refresh"))
        .unwrap();
    let study_id = study.id();
    let trial = storage.create_trial(study_id, None).unwrap();
    assert!(
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    storage.set_values(trial.id, &[0.5]).unwrap();
    assert!(
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap()
    );

    let mut reader =
        StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, study_id).unwrap();
    let cursor = reader.view().cursor();
    assert!(reader.policy_for("late").unwrap().is_none());

    let constraints = StateBlob::encode(
        CONSTRAINT_BLOB_KIND,
        CONSTRAINT_BLOB_VERSION,
        &TrialConstraints::new(vec![0.0]),
    )
    .unwrap();
    storage
        .put_state(pareto::constraint_scope(study_id, trial.id), constraints)
        .unwrap();
    let fan = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 23, vec![0.5])]);
    storage
        .put_state(
            seed_protocol::fan_scope(study_id, trial.id),
            StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan).unwrap(),
        )
        .unwrap();
    let late_policy = Open::new_with_linear(10.0..=20.0);
    study
        .register_policy(
            &SpacePolicy::new()
                .insert("late", late_policy.clone())
                .unwrap(),
        )
        .unwrap();

    let page = storage.sync(study_id, cursor).unwrap();
    assert_eq!(page.deltas, [] as [TrialDelta; 0]);
    assert_eq!(page.cursor, cursor);
    assert!(!page.more);

    reader.refresh().unwrap();
    let refreshed = reader
        .view()
        .all()
        .find(|candidate| candidate.id == trial.id)
        .unwrap();
    assert_eq!(refreshed.constraints, vec![0.0]);
    assert_eq!(refreshed.replicates, fan.tune);
    assert_eq!(reader.trial_fan(trial.id).unwrap(), Some(fan));
    assert_eq!(reader.policy_for("late").unwrap(), Some(late_policy));
    assert_eq!(reader.view().cursor(), cursor);
}

/// The read-only fixture keeps a writable handle alive while opening and
/// refreshing the observer. Exact query interleaving is not asserted here:
/// this crate enables neither rusqlite's `hooks` nor `trace` feature, so there
/// is no stable callback to release a writer between snapshot queries. The
/// backend's Atomic marker plus this live-writer exercise cover the available
/// observable contract without timing-based synchronization.
#[test]
fn read_only_reader_does_not_mutate_and_coexists_with_live_writer() {
    let (_dir, path) = lifecycle_temp_path("reader");
    let writer = SqliteStorage::try_new(&path).unwrap();
    let study = writer
        .create_study(StudyConfig::new("read-only-reader"))
        .unwrap();
    let first = writer.create_trial(study, None).unwrap();
    assert!(
        writer
            .try_transition(first.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    writer.set_values(first.id, &[0.25]).unwrap();
    assert!(
        writer
            .try_transition(first.id, TrialState::Running, TrialState::Complete)
            .unwrap()
    );

    let before = writer.sync(study, Cursor::BEGIN).unwrap().cursor;
    let read_only = Arc::new(SqliteStorage::try_new_read_only(&path).unwrap());
    let read_only_storage: Arc<dyn Storage> = Arc::<SqliteStorage>::clone(&read_only);
    let mut reader = StudyReader::try_new(read_only_storage, study).unwrap();
    assert_eq!(reader.consistency(), SnapshotConsistency::Atomic);
    assert_eq!(reader.view().len(), 1);
    assert_eq!(writer.sync(study, Cursor::BEGIN).unwrap().cursor, before);

    let _ = read_only.create_trial(study, None).unwrap_err();

    let _ = read_only
        .put_state(
            Scope::Study(study),
            StateBlob::new("observer-test", 1, serde_json::json!({"write": true})),
        )
        .unwrap_err();
    assert_eq!(writer.sync(study, Cursor::BEGIN).unwrap().cursor, before);

    let second = writer.create_trial(study, None).unwrap();
    assert!(
        writer
            .try_transition(second.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    writer.set_values(second.id, &[0.5]).unwrap();
    assert!(
        writer
            .try_transition(second.id, TrialState::Running, TrialState::Complete)
            .unwrap()
    );
    reader.refresh().unwrap();
    assert_eq!(reader.view().len(), 2);

    drop(reader);
    drop(read_only);
    drop(writer);
}

#[test]
fn sqlite_read_only_observer_preserves_live_wal_database_and_sidecars() {
    let (_dir, path) = lifecycle_temp_path("reader-wal-sidecars");
    let writer = SqliteStorage::try_new(&path).unwrap();
    assert_eq!(writer.journal_mode().unwrap(), "wal");
    let study = writer
        .create_study(StudyConfig::new("read-only-wal"))
        .unwrap();
    let trial = writer.create_trial(study, None).unwrap();
    assert!(
        writer
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    writer.set_values(trial.id, &[0.5]).unwrap();
    assert!(
        writer
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap()
    );

    let wal = sqlite_sidecar_path(&path, "wal");
    let shm = sqlite_sidecar_path(&path, "shm");
    assert!(wal.is_file(), "WAL sidecar must exist: {}", wal.display());
    assert!(
        shm.is_file(),
        "shared-memory sidecar must exist: {}",
        shm.display()
    );
    let before_rows = sqlite_table_dump(&writer);
    let before_main = fs::read(&path).unwrap();
    let before_entries = sqlite_directory_entries(path.parent().unwrap());

    let read_only = Arc::new(SqliteStorage::try_new_read_only(&path).unwrap());
    let read_only_storage: Arc<dyn Storage> = Arc::<SqliteStorage>::clone(&read_only);
    let mut reader = StudyReader::try_new(read_only_storage, study).unwrap();
    assert_eq!(reader.view().len(), 1);
    reader.refresh().unwrap();
    assert_eq!(reader.view().len(), 1);
    assert_eq!(sqlite_table_dump(&writer), before_rows);
    assert_eq!(fs::read(&path).unwrap(), before_main);
    assert!(wal.is_file(), "WAL sidecar disappeared during observation");
    assert!(
        shm.is_file(),
        "shared-memory sidecar disappeared during observation"
    );
    assert_eq!(
        sqlite_directory_entries(path.parent().unwrap()),
        before_entries
    );

    drop(reader);
    drop(read_only);
    drop(writer);
}

#[test]
fn sqlite_reader_refreshes_pending_outbox_without_mutating_database() {
    let (_dir, path) = lifecycle_temp_path("reader-pending-refresh");
    let writer = SqliteStorage::try_new(&path).unwrap();
    let study = writer
        .create_study(StudyConfig::new("pending-reader"))
        .unwrap();
    let key = pending_outbox(&writer, study, WorkerId::new(11));
    let before = sqlite_table_dump(&writer);

    let read_only = Arc::new(SqliteStorage::try_new_read_only(&path).unwrap());
    let mut reader = StudyReader::try_new(read_only, study).unwrap();
    let pending_finalizations = reader.pending_finalizations();
    let [pending_finalization] = pending_finalizations else {
        panic!("expected exactly one pending finalization");
    };
    assert_eq!(pending_finalization.key, key);
    assert_eq!(pending_finalization.phase, OutboxPhase::Initial);

    reader.refresh().unwrap();
    let pending_finalizations = reader.pending_finalizations();
    let [pending_finalization] = pending_finalizations else {
        panic!("expected exactly one pending finalization");
    };
    assert_eq!(pending_finalization.key, key);
    assert_eq!(pending_finalization.phase, OutboxPhase::Initial);
    assert_eq!(sqlite_table_dump(&writer), before);
    assert_eq!(
        writer
            .trial_lifecycle()
            .unwrap()
            .get_outbox(key)
            .unwrap()
            .unwrap()
            .phase,
        OutboxPhase::Initial
    );

    drop(reader);
    drop(writer);
}

#[test]
fn sqlite_reader_reports_corrupt_outbox_without_rewriting_database() {
    for (tag, column, replacement, expected) in [
        ("phase", "phase", "corrupt", "unknown outbox phase"),
        (
            "intent",
            "intent",
            r#"{"broken":true}"#,
            "finalization intent",
        ),
    ] {
        let (_dir, path) = lifecycle_temp_path(&format!("reader-corrupt-{tag}"));
        let writer = SqliteStorage::try_new(&path).unwrap();
        let study = writer
            .create_study(StudyConfig::new("corrupt-reader"))
            .unwrap();
        let key = pending_outbox(&writer, study, WorkerId::new(12));
        let read_only = Arc::new(SqliteStorage::try_new_read_only(&path).unwrap());
        let mut reader = StudyReader::try_new(read_only, study).unwrap();
        let before_snapshot = reader.snapshot().clone();

        {
            let conn = writer.lock().unwrap();
            let query = format!(
                "UPDATE outbox SET {column} = ?1
                 WHERE trial = ?2 AND worker = ?3 AND epoch = ?4"
            );
            conn.execute(
                &query,
                rusqlite::params![
                    replacement,
                    encode::to_i64(key.trial_id().get()),
                    encode::to_i64(key.worker().get()),
                    encode::to_i64(key.epoch()),
                ],
            )
            .unwrap();
        }
        let before_refresh = sqlite_table_dump(&writer);
        let error = reader
            .refresh()
            .expect_err("corrupt outbox must fail observation");
        assert!(
            matches!(error, Error::Storage(ref message) if message.contains(expected)),
            "unexpected corrupt-outbox error: {error:?}"
        );
        assert_eq!(reader.snapshot(), &before_snapshot);
        assert_eq!(sqlite_table_dump(&writer), before_refresh);

        drop(reader);
        drop(writer);
    }
}

thread_local! {
    /// Makes the next atomic import on this thread panic after its
    /// interpreter returns, while the outer transaction is still open.
    pub(super) static PANIC_INSIDE_IMPORT: Cell<bool> = const { Cell::new(false) };
}

/// a panic inside an atomic import rolls its outer transaction back.
/// The panicked handle then fails closed (its connection and operation gate are poisoned),
/// but it must not keep holding the database's write lock: another handle on
/// the same file can still write, and the import left nothing behind.
#[test]
fn sqlite_atomic_import_rolls_back_when_it_panics() {
    let dir = TempDir::new("sqlite-import-panic");
    let path = dir.join("study.db");
    let options = || SqliteOptions::new().busy_timeout_millis(250);
    let panicked = SqliteStorage::try_new_with_options(&path, options()).unwrap();
    let batch = ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("panicking-import"),
            user_attrs: UserAttrs::new(),
        }],
        trials: Vec::new(),
    };
    let unwound = thread::scope(|scope| {
        scope
            .spawn(|| {
                PANIC_INSIDE_IMPORT.with(|armed| armed.set(true));
                panicked.import_batch(&batch)
            })
            .join()
    });
    assert!(unwound.is_err(), "the injected panic must fire");

    let other = SqliteStorage::try_new_with_options(&path, options()).unwrap();
    let after = other
        .create_study(StudyConfig::new("after-panic"))
        .expect("the panicked import must not keep the database write lock");
    assert_eq!(
        after,
        StudyId::new(1),
        "the panicked import must leave no study"
    );
    assert!(matches!(
        panicked.create_study(StudyConfig::new("must-fail-closed")),
        Err(Error::Storage(_))
    ));
    drop(panicked);
}

/// an error from an atomic import's `COMMIT` leaves the import's
/// outcome unknown, because `SQLite` may report one after the transaction
/// became durable. It is the typed `OutcomeUncertain`, not `Storage` text a
/// caller could read as "nothing happened" and resubmit.
///
/// The commit fails for real: a TEMP trigger turns the import's study insert
/// into a dangling row of a TEMP table whose foreign key is deferred, and
/// `SQLite` checks a deferred foreign key only at `COMMIT`. That failure left
/// the transaction open and the cleanup rollback undid it, which the caller
/// still cannot know.
#[test]
fn sqlite_atomic_import_commit_failure_is_outcome_uncertain() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    storage
        .lock()
        .unwrap()
        .execute_batch(
            "CREATE TEMP TABLE commit_parent(id INTEGER PRIMARY KEY);
             CREATE TEMP TABLE commit_child(
                 parent INTEGER REFERENCES commit_parent(id) DEFERRABLE INITIALLY DEFERRED
             );
             CREATE TEMP TRIGGER fail_import_commit AFTER INSERT ON main.study
             BEGIN INSERT INTO commit_child(parent) VALUES (1); END;",
        )
        .unwrap();
    let batch = ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("uncertain-import"),
            user_attrs: UserAttrs::new(),
        }],
        trials: Vec::new(),
    };

    let error = storage.import_batch(&batch).unwrap_err();
    assert!(
        matches!(
            &error,
            Error::OutcomeUncertain(message) if message.starts_with("sqlite: atomic import commit")
        ),
        "{error:?}"
    );
    assert!(!error.is_retryable());

    // The cleanup rollback ran: the handle holds no stray transaction and the
    // failed import left no study behind.
    storage
        .lock()
        .unwrap()
        .execute_batch("DROP TRIGGER temp.fail_import_commit;")
        .unwrap();
    assert_eq!(
        storage
            .create_study(StudyConfig::new("after-uncertain"))
            .unwrap(),
        StudyId::new(1)
    );
}

/// An error from an ordinary write's `COMMIT` has the same uncertain outcome
/// as an atomic import's commit error. The mutation may have become
/// durable before `SQLite` reported the error, so callers must not blindly
/// retry it as a fresh operation.
///
/// A deferred foreign key makes the commit fail deterministically after the
/// study insert, exercising the real transaction commit path.
#[test]
fn sqlite_write_commit_failure_is_outcome_uncertain() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    storage
        .lock()
        .unwrap()
        .execute_batch(
            "CREATE TEMP TABLE commit_parent(id INTEGER PRIMARY KEY);
             CREATE TEMP TABLE commit_child(
                 parent INTEGER REFERENCES commit_parent(id) DEFERRABLE INITIALLY DEFERRED
             );
             CREATE TEMP TRIGGER fail_write_commit AFTER INSERT ON main.study
             BEGIN INSERT INTO commit_child(parent) VALUES (1); END;",
        )
        .unwrap();

    let error = storage
        .create_study(StudyConfig::new("uncertain-write"))
        .unwrap_err();
    assert!(
        matches!(
            &error,
            Error::OutcomeUncertain(message) if message.starts_with("sqlite: write commit")
        ),
        "{error:?}"
    );
    assert!(!error.is_retryable());

    // The failed commit was rolled back by transaction drop and did not leave
    // the connection in a transaction that would block the next write.
    storage
        .lock()
        .unwrap()
        .execute_batch("DROP TRIGGER temp.fail_write_commit;")
        .unwrap();
    assert_eq!(
        storage
            .create_study(StudyConfig::new("after-uncertain-write"))
            .unwrap(),
        StudyId::new(1)
    );
}

#[test]
fn sqlite_atomic_import_rolls_back_a_late_failure() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let existing = storage.create_study(StudyConfig::new("retained")).unwrap();
    storage
        .set_study_user_attr(existing, "retained", serde_json::json!(true))
        .unwrap();
    let retained_trial = storage.create_trial(existing, None).unwrap();
    storage
        .set_trial_user_attr(retained_trial.id, "retained-trial", serde_json::json!(true))
        .unwrap();

    let distribution = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let batch = ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("atomic-import"),
            user_attrs: UserAttrs::from([(String::from("source"), serde_json::json!(true))]),
        }],
        trials: vec![
            ImportTrial {
                study: 0,
                params: vec![ParamWrite {
                    name: String::from("x"),
                    distribution: distribution.clone(),
                    value: ParamValue::F64(0.25),
                }],
                intermediates: vec![Intermediate {
                    step: 1,
                    values: vec![0.5],
                }],
                user_attrs: UserAttrs::new(),
                constraints: Some(vec![-1.0]),
                outcome: ImportOutcome::Complete(vec![0.25]),
            },
            ImportTrial {
                study: 0,
                params: Vec::new(),
                intermediates: Vec::new(),
                user_attrs: UserAttrs::new(),
                constraints: Some(vec![-1.0, 0.0]),
                outcome: ImportOutcome::Complete(vec![0.75]),
            },
        ],
    };

    assert!(matches!(
        storage.import_batch(&batch),
        Err(Error::Conflict(_))
    ));
    assert_eq!(storage.study_config(existing).unwrap().name(), "retained");
    assert_eq!(
        storage.study_user_attrs(existing).unwrap()["retained"],
        serde_json::json!(true)
    );
    let _ = storage.study_config(StudyId::new(2)).unwrap_err();
    assert_eq!(
        storage.get_trial(retained_trial.id).unwrap().user_attrs["retained-trial"],
        serde_json::json!(true)
    );

    let committed = ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("after-rollback"),
            user_attrs: UserAttrs::new(),
        }],
        trials: vec![ImportTrial {
            study: 0,
            params: vec![ParamWrite {
                name: String::from("x"),
                distribution,
                value: ParamValue::F64(0.5),
            }],
            intermediates: vec![Intermediate {
                step: 2,
                values: vec![0.75],
            }],
            user_attrs: UserAttrs::from([(String::from("note"), serde_json::json!("kept"))]),
            constraints: Some(vec![-1.0]),
            outcome: ImportOutcome::Complete(vec![0.5]),
        }],
    };
    let result = storage.import_batch(&committed).unwrap();
    assert_eq!(result.study_ids, vec![StudyId::new(2)]);
    let imported = storage.get_trial(TrialId::new(2)).unwrap();
    assert_eq!(imported.study, StudyId::new(2));
    assert_eq!(imported.state, TrialState::Complete);
    assert_eq!(imported.values, Some(vec![0.5]));
    assert_eq!(
        imported.intermediates,
        vec![Intermediate {
            step: 2,
            values: vec![0.75],
        }]
    );
    assert_eq!(imported.user_attrs["note"], serde_json::json!("kept"));
}

#[test]
fn sqlite_finalization_claim_fences_legacy_and_stale_writes() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-finalization"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();

    assert_eq!(
        lifecycle.observe_finalization(study).unwrap(),
        FinalizationObservation::new(study, 0, 0, FinalizationHold::Vacant)
    );
    assert!(
        storage
            .get_state(&finalization::finalization_scope(study))
            .unwrap()
            .is_none()
    );
    storage
        .put_state(
            Scope::Sampler(study),
            StateBlob::new("sampler", 1, serde_json::json!({"legacy": true})),
        )
        .unwrap();

    let first = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .unwrap();
    assert_eq!(first, FinalizationToken::new(study, 1));
    assert!(matches!(
        lifecycle.acquire_finalization(FinalizationAcquireRequest::new(study)),
        Err(Error::Backpressure(_))
    ));
    assert!(matches!(
        storage.put_state(
            finalization::finalization_scope(study),
            StateBlob::new("forged", 1, serde_json::json!({}))
        ),
        Err(Error::Unsupported(_))
    ));

    let observation = lifecycle.observe_finalization(study).unwrap();
    let second = lifecycle
        .acquire_finalization(
            FinalizationAcquireRequest::new(study).with_stale_observation(observation),
        )
        .unwrap();
    assert!(matches!(
        storage.put_state(
            Scope::Sampler(study),
            StateBlob::new("sampler", 1, serde_json::json!({}))
        ),
        Err(Error::LeaseLost)
    ));

    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    let trial_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(7),
            7,
        ))
        .unwrap();
    let intent = FinalizationIntent::new().with_sampler_state(StateBlob::new(
        "sampler",
        1,
        serde_json::json!({"count": 1}),
    ));
    assert!(matches!(
        lifecycle.terminal_with_intent(
            TerminalRequest::new(trial_token, TerminalOutcome::Complete(vec![1.0])),
            intent.clone(),
        ),
        Err(Error::LeaseLost)
    ));
    assert!(matches!(
        lifecycle.mutate_owned(
            first,
            FencedMutationRequest::new(
                trial_token,
                FencedMutation::PauseWithState {
                    sampler_state: Some(StateBlob::new(
                        "sampler",
                        1,
                        serde_json::json!({"count": 2}),
                    )),
                    scheduler_state: None,
                },
            ),
        ),
        Err(Error::LeaseLost)
    ));

    let key = lifecycle
        .terminal_with_intent_owned(
            second,
            TerminalRequest::new(trial_token, TerminalOutcome::Complete(vec![1.0])),
            intent,
        )
        .unwrap();
    let advance = OutboxAdvanceRequest::new(key, OutboxPhase::Initial);
    assert!(matches!(
        lifecycle.advance_outbox(advance.clone()),
        Err(Error::LeaseLost)
    ));
    assert_eq!(
        lifecycle
            .advance_outbox_owned(second, advance, OperationId::NONE)
            .unwrap(),
        OutboxPhase::Sampler
    );
    assert_eq!(
        lifecycle
            .advance_outbox_owned(
                second,
                OutboxAdvanceRequest::new(key, OutboxPhase::Sampler),
                OperationId::NONE,
            )
            .unwrap(),
        OutboxPhase::Scheduler
    );
    lifecycle.release_finalization(second).unwrap();
    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Scheduler))
            .unwrap(),
        OutboxPhase::Resume
    );

    assert!(matches!(
        lifecycle.release_finalization(first),
        Err(Error::LeaseLost)
    ));
}

#[test]
fn sqlite_finalization_noop_replays_survive_activation() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-finalization-noop"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(3),
            3,
        ))
        .unwrap();
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![1.0])),
            FinalizationIntent::default(),
        )
        .unwrap();
    lifecycle
        .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial))
        .unwrap();
    for phase in [
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, phase))
            .unwrap();
    }
    lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .unwrap();

    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial))
            .unwrap(),
        OutboxPhase::Done
    );
    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Done))
            .unwrap(),
        OutboxPhase::Done
    );
}

// Create a completed trial whose outbox has reached the Effects phase.
fn sqlite_effects_outbox(storage: &SqliteStorage, study: StudyId) -> OutboxKey {
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = sqlite_reservation(storage, study, 1);
    let token = sqlite_claim(storage, reservation);
    let key = OutboxKey::from_token(token);
    lifecycle
        .terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![1.0]),
        ))
        .unwrap();
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
    ] {
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, phase))
            .unwrap();
    }
    key
}

#[test]
fn sqlite_effects_legacy_state_write_is_fenced_after_finalization_activation() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-effects-legacy-fence"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let key = sqlite_effects_outbox(&storage, study);
    let owner = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .unwrap();
    lifecycle.release_finalization(owner).unwrap();
    let before = storage.get_state(&Scope::Sampler(study)).unwrap();

    assert!(matches!(
        lifecycle.advance_outbox(
            OutboxAdvanceRequest::new(key, OutboxPhase::Effects).with_sampler_state(
                StateBlob::new("sampler", 1, serde_json::json!({"generation": 2}))
            )
        ),
        Err(Error::LeaseLost)
    ));
    assert_eq!(storage.get_state(&Scope::Sampler(study)).unwrap(), before);
    assert_eq!(
        lifecycle.get_outbox(key).unwrap().unwrap().phase,
        OutboxPhase::Effects
    );
}

#[test]
fn sqlite_done_outbox_replay_skips_invalid_requested_state_header() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-done-outbox-corrupt-state"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let key = sqlite_effects_outbox(&storage, study);
    assert_eq!(
        lifecycle.get_outbox(key).unwrap().unwrap().phase,
        OutboxPhase::Effects
    );
    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Effects))
            .unwrap(),
        OutboxPhase::Done
    );
    assert_eq!(
        lifecycle.get_outbox(key).unwrap().unwrap().phase,
        OutboxPhase::Done
    );
    storage
        .lock()
        .unwrap()
        .execute(
            "INSERT INTO state(scope, owner, name, kind, version, data)
             VALUES ('sampler', ?1, '', 'sampler', -1, '{}')",
            [i64::try_from(study.get()).unwrap()],
        )
        .unwrap();
    let state_header = || {
        storage
            .lock()
            .unwrap()
            .query_row(
                "SELECT kind, version FROM state WHERE scope = 'sampler' AND owner = ?1 AND name = ''",
                [i64::try_from(study.get()).unwrap()],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
            )
            .unwrap()
    };
    let before_header = state_header();
    assert_eq!(before_header, ("sampler".to_owned(), -1));

    assert_eq!(
        lifecycle
            .advance_outbox(
                OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_sampler_state(
                    StateBlob::new("sampler", 1, serde_json::json!({"generation": 1}))
                )
            )
            .unwrap(),
        OutboxPhase::Done
    );
    assert_eq!(state_header(), before_header);
}

#[test]
fn sqlite_finalization_claim_survives_reopen_and_takeover() {
    let (_dir, path) = lifecycle_temp_path("finalization-reopen");
    let (study, first, observed) = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(StudyConfig::new("sqlite-finalization-reopen"))
            .unwrap();
        let lifecycle = storage.trial_lifecycle().unwrap();
        let first = lifecycle
            .acquire_finalization(FinalizationAcquireRequest::new(study))
            .unwrap();
        let observed = lifecycle.renew_finalization(first).unwrap();
        (study, first, observed)
    };

    let reopened = SqliteStorage::try_new(&path).unwrap();
    let lifecycle = reopened.trial_lifecycle().unwrap();
    assert_eq!(lifecycle.observe_finalization(study).unwrap(), observed);
    assert!(matches!(
        lifecycle.acquire_finalization(FinalizationAcquireRequest::new(study)),
        Err(Error::Backpressure(_))
    ));
    let takeover = lifecycle
        .acquire_finalization(
            FinalizationAcquireRequest::new(study).with_stale_observation(observed),
        )
        .unwrap();
    assert_eq!(takeover, FinalizationToken::new(study, first.fence() + 1));
    assert!(matches!(
        lifecycle.renew_finalization(first),
        Err(Error::LeaseLost)
    ));
    assert_eq!(
        lifecycle.observe_finalization(study).unwrap(),
        FinalizationObservation::new(
            study,
            takeover.fence(),
            observed.heartbeat_seq(),
            FinalizationHold::Held
        )
    );
    lifecycle.release_finalization(takeover).unwrap();
    assert_eq!(
        lifecycle.observe_finalization(study).unwrap(),
        FinalizationObservation::new(
            study,
            takeover.fence(),
            observed.heartbeat_seq(),
            FinalizationHold::Vacant
        )
    );
    assert!(matches!(
        reopened.put_state(
            Scope::Sampler(study),
            StateBlob::new("sampler", 1, serde_json::json!({"stale": true}))
        ),
        Err(Error::LeaseLost)
    ));
    drop(reopened);
}

#[cfg(feature = "importance")]
#[test]
fn sqlite_study_reader_excludes_malformed_objectives_from_importance() {
    let storage = Arc::new(SqliteStorage::try_new_in_memory().unwrap());
    let distribution = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let space =
        SpaceSchema::try_new([ParamSpec::try_new("x", distribution.clone()).unwrap()]).unwrap();
    let study = storage
        .create_study(StudyConfig::new("malformed-importance").with_space(space))
        .unwrap();

    let add_complete = |x: f64, value: f64| {
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .write_params(
                trial.id,
                &[ParamWrite {
                    name: "x".to_owned(),
                    distribution: distribution.clone(),
                    value: ParamValue::F64(x),
                }],
            )
            .unwrap();
        assert!(
            storage
                .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
                .unwrap()
        );
        storage.set_values(trial.id, &[value]).unwrap();
        assert!(
            storage
                .try_transition(trial.id, TrialState::Running, TrialState::Complete)
                .unwrap()
        );
        trial.id
    };

    let valid = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        .into_iter()
        .map(|x| add_complete(x, x))
        .collect::<Vec<_>>();
    let reader_storage: Arc<dyn Storage> = Arc::<SqliteStorage>::clone(&storage);
    let mut reader = StudyReader::try_new(reader_storage, study).unwrap();
    let before = importance::param_importances_snapshot(reader.snapshot(), 0).unwrap();
    let [first] = before.as_slice() else {
        panic!("expected exactly one importance");
    };
    assert_eq!(first.name, "x");

    let nan = add_complete(6.0, f64::NAN);
    let wrong_arity = storage.create_trial(study, None).unwrap();
    storage
        .write_params(
            wrong_arity.id,
            &[ParamWrite {
                name: "x".to_owned(),
                distribution: distribution.clone(),
                value: ParamValue::F64(7.0),
            }],
        )
        .unwrap();
    assert!(
        storage
            .try_transition(wrong_arity.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    storage
        .report(wrong_arity.id, 7, &[-100.0, 9_999.0])
        .unwrap();
    assert!(
        storage
            .try_transition(wrong_arity.id, TrialState::Running, TrialState::Pruned)
            .unwrap()
    );

    reader.refresh().unwrap();
    let visible: Vec<_> = reader.view().visible().map(|trial| trial.id).collect();
    assert!(visible.contains(&nan));
    assert!(visible.contains(&wrong_arity.id));
    assert!(
        reader
            .view()
            .all()
            .find(|trial| trial.id == nan)
            .unwrap()
            .objective_value()
            .unwrap()[0]
            .is_nan()
    );
    assert_eq!(
        reader
            .view()
            .all()
            .find(|trial| trial.id == wrong_arity.id)
            .unwrap()
            .objective_value(),
        Some(&[-100.0, 9_999.0][..])
    );
    assert_eq!(
        reader.snapshot().best_trial().map(|trial| trial.id),
        Some(valid[0])
    );
    assert_eq!(
        importance::param_importances_snapshot(reader.snapshot(), 0).unwrap(),
        before,
        "malformed objective records must not alter canonical importance"
    );
}

/// Frames in the WAL since its last truncation, then truncates it again.
fn wal_frames_since_truncation(storage: &SqliteStorage) -> i64 {
    let conn = storage.lock().unwrap();
    let frames = conn
        .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |row| row.get(1))
        .unwrap();
    let busy: i64 = conn
        .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0))
        .unwrap();
    assert_eq!(busy, 0, "no reader blocks the truncation");
    frames
}

/// A batched renewal commits once for the whole batch: its WAL holds
/// each touched page once, where the same renewals one by one commit (and
/// write those pages) once per trial.
#[test]
fn a_batched_renewal_is_one_commit() {
    const LIVE: u64 = 8;
    let (_dir, path) = lifecycle_temp_path("renew-batch");
    let storage = SqliteStorage::try_new(&path).unwrap();
    let study = storage
        .create_study(StudyConfig::new("lifecycle-renew-batch"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let tokens: Vec<_> = (0..LIVE)
        .map(|worker| {
            let ReservationOutcome::Created(reservation) = lifecycle
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(LIVE)))
                .unwrap()
            else {
                panic!("the lifecycle budget admits {LIVE} trials");
            };
            lifecycle
                .claim(ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new(worker + 1),
                    10,
                ))
                .unwrap()
        })
        .collect();
    let requests: Vec<_> = tokens
        .iter()
        .map(|token| RenewRequest::new(*token, 20))
        .collect();
    wal_frames_since_truncation(&storage);

    let answers = lifecycle.renew_batch(&requests).unwrap();
    let batched = wal_frames_since_truncation(&storage);
    for request in &requests {
        lifecycle.renew(*request).unwrap();
    }
    let one_by_one = wal_frames_since_truncation(&storage);

    let seqs: Vec<u64> = answers
        .into_iter()
        .map(|answer| answer.unwrap().heartbeat_seq())
        .collect();
    assert_eq!(seqs, vec![2; tokens.len()]);
    assert!(
        batched > 0 && batched * 2 <= one_by_one,
        "{batched} WAL frames for the batch, {one_by_one} one by one"
    );
}

fn multi_objective_config(name: &str) -> StudyConfig {
    StudyConfig::new(name)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap()
}

fn write_pruned_terminal(
    storage: &SqliteStorage,
    study: StudyId,
    values: Option<Vec<f64>>,
    owned: bool,
    intermediates: &[Intermediate],
) -> TrialId {
    let token = sqlite_claim(storage, sqlite_reservation(storage, study, 100));
    let lifecycle = storage.trial_lifecycle().unwrap();
    for report in intermediates {
        lifecycle
            .fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::Report {
                    step: report.step,
                    values: report.values.clone(),
                },
            ))
            .unwrap();
    }
    let request = TerminalRequest::new(token, TerminalOutcome::Pruned(values));
    if owned {
        let finalizer = lifecycle
            .acquire_finalization(FinalizationAcquireRequest::new(study))
            .unwrap();
        lifecycle
            .terminal_with_intent_owned(finalizer, request, FinalizationIntent::default())
            .unwrap();
        lifecycle.release_finalization(finalizer).unwrap();
    } else {
        lifecycle.terminal(request).unwrap();
    }
    token.trial_id()
}

fn assert_pruned_terminal_reopens(values: Option<&[f64]>) {
    let bits = |values: Option<&[f64]>| {
        values.map(|values| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        })
    };
    for owned in [false, true] {
        for has_intermediates in [false, true] {
            let (_dir, path) = lifecycle_temp_path("pruned-values");
            let intermediates = if has_intermediates {
                vec![Intermediate {
                    step: 2,
                    values: vec![0.55, 4.0],
                }]
            } else {
                vec![]
            };
            let trial = {
                let storage = SqliteStorage::try_new(&path).unwrap();
                let study = storage
                    .create_study(multi_objective_config("pruned"))
                    .unwrap();
                write_pruned_terminal(
                    &storage,
                    study,
                    values.map(<[f64]>::to_vec),
                    owned,
                    &intermediates,
                )
            };
            let storage = SqliteStorage::try_new(&path).unwrap();
            let frozen = storage.get_trial(trial).unwrap();
            assert_eq!(frozen.state, TrialState::Pruned);
            assert_eq!(frozen.intermediates, intermediates);
            assert_eq!(bits(frozen.values.as_deref()), bits(values));
            let records = storage.trial_lifecycle().unwrap().list_outbox().unwrap();
            let TerminalOutcome::Pruned(outbox_values) = &records[0].terminal else {
                panic!("expected a pruned outbox terminal")
            };
            assert_eq!(bits(outbox_values.as_deref()), bits(values));
        }
    }
}

#[test]
fn pruned_terminal_values_survive_reopen() {
    for values in [
        vec![0.7, 3.0],
        vec![-0.0, f64::INFINITY],
        vec![f64::NAN, f64::NEG_INFINITY],
    ] {
        assert_pruned_terminal_reopens(Some(&values));
    }
}

#[test]
fn pruned_terminal_without_values_stays_none_after_reopen() {
    assert_pruned_terminal_reopens(None);
}

#[cfg(feature = "optuna-compat")]
#[test]
fn optuna_pruned_vectors_survive_sqlite_reopen_with_and_without_intermediates() {
    for has_values in [false, true] {
        for has_intermediates in [false, true] {
            for template in [false, true] {
                let (_dir, path) = lifecycle_temp_path("optuna-pruned");
                let values = if has_values { "[0.7,3.0]" } else { "null" };
                let intermediate = if has_intermediates {
                    r#"{"2":0.55}"#
                } else {
                    "{}"
                };
                let trial = if template {
                    format!(
                        r#"{{"op_code":4,"study_id":0,"state":2,"value":null,"values":{values},"distributions":{{}},"params":{{}},"user_attrs":{{}},"system_attrs":{{}},"intermediate_values":{intermediate}}}"#
                    )
                } else {
                    let report = if has_intermediates {
                        r#"{"op_code":7,"trial_id":0,"step":2,"intermediate_value":0.55}"#
                    } else {
                        ""
                    };
                    format!(
                        "{{\"op_code\":4,\"study_id\":0}}\n{report}\n{{\"op_code\":6,\"trial_id\":0,\"state\":2,\"values\":{values}}}"
                    )
                };
                let text = format!(
                    "{{\"op_code\":0,\"study_name\":\"pruned\",\"directions\":[1,2]}}\n{trial}\n"
                );
                {
                    let storage = SqliteStorage::try_new(&path).unwrap();
                    let report =
                        optuna_compat::import_journal(io::Cursor::new(text), &storage).unwrap();
                    assert_eq!(report.committed, 1);
                    assert_eq!(report.incompatible, 0);
                }
                let storage = SqliteStorage::try_new(&path).unwrap();
                let trial = storage.get_trial(TrialId::new(1)).unwrap();
                assert_eq!(trial.state, TrialState::Pruned);
                assert_eq!(
                    trial.intermediates,
                    if has_intermediates {
                        vec![Intermediate {
                            step: 2,
                            values: vec![0.55],
                        }]
                    } else {
                        vec![]
                    }
                );
                assert_eq!(trial.values, has_values.then(|| vec![0.7, 3.0]));
            }
        }
    }
}

#[test]
fn v7_migration_keeps_all_rows_and_allows_pruned_vectors() {
    let (_dir, path) = lifecycle_temp_path("v7-migration");
    let (study, completed, before) = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(multi_objective_config("legacy-v7"))
            .unwrap();
        storage
            .set_study_user_attr(study, "source", serde_json::json!("v7"))
            .unwrap();
        sqlite_seed_seams(&storage, study);
        let token = sqlite_claim(&storage, sqlite_reservation(&storage, study, 100));
        let lifecycle = storage.trial_lifecycle().unwrap();
        lifecycle
            .fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::Report {
                    step: 1,
                    values: vec![1.0, 2.0],
                },
            ))
            .unwrap();
        lifecycle
            .terminal(TerminalRequest::new(
                token,
                TerminalOutcome::Complete(vec![0.25, 3.0]),
            ))
            .unwrap();
        storage
            .lock()
            .unwrap()
            .execute_batch(
                "UPDATE atune_meta SET value = '7' WHERE key = 'schema_version';
             PRAGMA user_version = 7;",
            )
            .unwrap();
        let before = sqlite_table_dump(&storage);
        (study, storage.get_trial(token.trial_id()).unwrap(), before)
    };
    assert_eq!(SqliteStorage::schema_version(&path).unwrap(), Some(7));
    let storage = SqliteStorage::try_new(&path).unwrap();
    assert_eq!(SqliteStorage::schema_version(&path).unwrap(), Some(8));
    assert_eq!(storage.get_trial(completed.id).unwrap(), completed);
    let data_rows = |rows: Vec<(String, Vec<Vec<Value>>)>| {
        rows.into_iter()
            .filter(|(name, _)| name != "atune_meta")
            .collect::<Vec<_>>()
    };
    assert_eq!(data_rows(sqlite_table_dump(&storage)), data_rows(before));
    let mirrored: String = storage
        .lock()
        .unwrap()
        .query_row(
            "SELECT value FROM atune_meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(mirrored, "8");
    let trial = write_pruned_terminal(&storage, study, Some(vec![0.7, 3.0]), false, &[]);
    drop(storage);
    let storage = SqliteStorage::try_new(&path).unwrap();
    assert_eq!(
        storage.get_trial(trial).unwrap().values,
        Some(vec![0.7, 3.0])
    );
    assert_eq!(storage.get_trial(trial).unwrap().state, TrialState::Pruned);
}

#[test]
fn v7_version_gate_refuses_a_v8_database_without_writing() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let before = sqlite_table_dump(&storage);
    let conn = storage.lock().unwrap();
    let found = super::schema::version_of(&conn).unwrap();
    let error = super::schema::check_supported_version(found, 7).unwrap_err();
    assert!(matches!(error, Error::Storage(message)
        if message.contains("version 8") && message.contains("version 7")));
    drop(conn);
    assert_eq!(sqlite_table_dump(&storage), before);
}

#[test]
fn poisoned_sqlite_locks_report_storage_error_with_resource_name() {
    /// Poisons `mutex` by panicking on a joined thread while holding it.
    fn poison<T: Send>(mutex: &Mutex<T>) {
        thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _guard = mutex.lock().unwrap();
                    panic!("poison test lock");
                })
                .join()
                .unwrap_err();
        });
    }

    let conn_poisoned = SqliteStorage::try_new_in_memory().unwrap();
    poison(&conn_poisoned.conn);
    assert!(matches!(
        conn_poisoned.lock().unwrap_err(),
        Error::Storage(message) if message == "sqlite :memory:: connection lock poisoned"
    ));

    let op_poisoned = SqliteStorage::try_new_in_memory().unwrap();
    poison(&op_poisoned.operation_gate);
    assert!(matches!(
        op_poisoned.operation_lock().unwrap_err(),
        Error::Storage(message) if message == "sqlite :memory:: operation lock poisoned"
    ));
}

#[test]
fn stale_failure_obeys_finalization_fence_for_each_state_kind() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("stale-state-fence"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(31),
            10,
        ))
        .unwrap();
    let observation = lifecycle.observe(reservation.trial_id()).unwrap();

    // The active finalization claim owns both canonical state scopes; a
    // stale writer supplies no finalization token for either one.
    for intent in [
        FinalizationIntent::new().with_sampler_state(StateBlob::new(
            "sampler",
            1,
            serde_json::json!({"generation": 2}),
        )),
        FinalizationIntent::new().with_scheduler_state(StateBlob::new(
            "scheduler",
            1,
            serde_json::json!({"rung": 2}),
        )),
    ] {
        assert!(matches!(
            lifecycle.fail_stale(
                FailStaleRequest::new(observation, 0, u64::MAX, "stale").with_intent(intent),
            ),
            Err(Error::LeaseLost)
        ));
    }
    assert_eq!(
        lifecycle.observe_finalization(study).unwrap(),
        // One acquire advances the fence from zero to one; no canonical write
        // advanced its generation, and the acquire still holds the claim.
        FinalizationObservation::new(study, 1, 0, FinalizationHold::Held)
    );
    assert_eq!(
        storage.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Running
    );
    assert_eq!(storage.get_state(&Scope::Sampler(study)).unwrap(), None);
    assert_eq!(storage.get_state(&Scope::Scheduler(study)).unwrap(), None);
}

#[test]
fn stale_failure_persists_both_states_and_reports_success() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("stale-state-persistence"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(32),
            10,
        ))
        .unwrap();
    let observation = lifecycle.observe(reservation.trial_id()).unwrap();
    let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 2}));
    let scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 2}));

    // The expected blobs are the exact values supplied by this request;
    // successful stale finalization publishes both canonical scopes.
    assert!(
        lifecycle
            .fail_stale(
                FailStaleRequest::new(observation, 0, u64::MAX, "stale").with_intent(
                    FinalizationIntent::new()
                        .with_sampler_state(sampler.clone())
                        .with_scheduler_state(scheduler.clone()),
                ),
            )
            .unwrap()
    );
    assert_eq!(
        storage.get_state(&Scope::Sampler(study)).unwrap(),
        Some(sampler)
    );
    assert_eq!(
        storage.get_state(&Scope::Scheduler(study)).unwrap(),
        Some(scheduler)
    );
    let failed = storage.get_trial(reservation.trial_id()).unwrap();
    assert_eq!(failed.state, TrialState::Failed);
    assert_eq!(failed.error.as_deref(), Some("stale"));
}

#[test]
fn stale_failure_reports_lost_trial_update_as_noop() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("stale-update-lost-race"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    let owner = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(33),
            10,
        ))
        .unwrap();
    let observation = lifecycle.observe(reservation.trial_id()).unwrap();

    // Force the guarded state update to affect zero rows after stale planning.
    storage
        .lock()
        .unwrap()
        .execute_batch(
            "CREATE TRIGGER ignore_stale_trial_failure
             BEFORE UPDATE OF state ON trial
             WHEN NEW.state = 'failed'
             BEGIN
                 SELECT RAISE(IGNORE);
             END;",
        )
        .unwrap();

    assert!(
        !lifecycle
            .fail_stale(FailStaleRequest::new(observation, 0, u64::MAX, "stale"))
            .unwrap()
    );
    assert_eq!(
        lifecycle.observe(reservation.trial_id()).unwrap(),
        observation
    );
    assert_eq!(lifecycle.list_outbox().unwrap(), []);
    assert_eq!(lifecycle.observe_finalization(study).unwrap().fence(), 0);
    assert_eq!(owner.trial_id(), reservation.trial_id());
}
