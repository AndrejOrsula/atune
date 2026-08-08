//! Unit tests for the parts of the backend that are not expressible through
//! the [`Storage`] trait: the column encodings, the schema-version ladder, and
//! the claims the module documentation makes about `SQLite` itself.
//!
//! The trait-level contract is asserted by the shared conformance suite, which
//! runs against this backend in `tests/sqlite_storage.rs`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests may panic and compare exact constants"
)]

use super::encode::{
    TAG_NAN, TAG_NEG_ZERO, join_f64, param_columns, param_from_columns, scope_key, seq_bound,
    split_f64, state_from_text, state_text, to_i64, to_u64,
};
use super::schema::SCHEMA_VERSION;
use super::{MAX_BUSY_TIMEOUT_MILLIS, SqliteOptions, SqliteStorage};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::pareto::{
    CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints, constraint_scope,
};
use atune_core::seed_protocol::{Aggregate, SeedProtocol};
use atune_core::space::ParamValue;
use atune_core::storage::{
    ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation, FencedMutationRequest,
    FinalizationIntent, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPhase, RenewRequest,
    ReplacementOutcome, ReplacementSpec, ReservationOutcome, ReserveAndCreateRequest, Scope,
    StateBlob, Storage, StudyCreateOutcome, StudyLoadOutcome, StudySummary, TerminalOutcome,
    TerminalRequest,
};
use atune_core::study::{StudyBuilder, StudyConfig};
use atune_core::trial::{TrialState, TrialTemplate};
use rusqlite::{Connection, OptionalExtension};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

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

    let mut state: u64 = 0x243F_6A88_85A3_08D3;
    let mut checked = 0_u32;
    let mut nans = 0_u32;
    for i in 0..20_000_i64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let value = f64::from_bits(state);
        let (real, tag) = split_f64(value);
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
        let back = join_f64("a swept value", real, tag.as_deref()).unwrap();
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
    let signalling = f64::from_bits(0xFFF0_84CD_1120_CE01);
    assert!(signalling.is_nan() && signalling.is_sign_negative());
    let (real, tag) = split_f64(signalling);
    let back = join_f64("a NaN", real, tag).unwrap();
    assert!(back.is_nan());
    assert_ne!(back.to_bits(), signalling.to_bits());
    assert_eq!(back.to_bits(), f64::NAN.to_bits());
}

#[test]
fn the_two_untellable_floats_travel_as_tags() {
    assert_eq!(split_f64(f64::NAN), (None, Some(TAG_NAN)));
    assert_eq!(split_f64(-0.0), (None, Some(TAG_NEG_ZERO)));
    assert_eq!(split_f64(0.0), (Some(0.0), None));
    assert_eq!(split_f64(f64::INFINITY), (Some(f64::INFINITY), None));

    assert!(join_f64("x", None, Some(TAG_NAN)).unwrap().is_nan());
    assert!(
        join_f64("x", None, Some(TAG_NEG_ZERO))
            .unwrap()
            .is_sign_negative()
    );
    // Neither column set, or both, is corruption — reported, never guessed at.
    assert!(join_f64("x", None, None).is_err());
    assert!(join_f64("x", Some(1.0), Some("nonsense")).is_err());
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
        assert_eq!(to_u64(to_i64(value)), value, "{value} did not round-trip");
    }
}

/// A cursor above `i64::MAX` must mean "beyond everything", not wrap to a
/// negative bound and return the whole study.
#[test]
fn a_cursor_from_the_future_saturates_instead_of_wrapping() {
    assert_eq!(seq_bound(0), 0);
    assert_eq!(seq_bound(7), 7);
    assert_eq!(seq_bound(u64::MAX), i64::MAX);
    assert_eq!(seq_bound(u64::MAX / 2), i64::MAX);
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
        assert_eq!(state_from_text(state_text(state)).unwrap(), state);
    }
    assert!(state_from_text("zombie").is_err());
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
        let (kind, num, tag, int_value) = param_columns(&value);
        let back = param_from_columns("p", kind, num, tag, int_value).unwrap();
        match (value, back) {
            (ParamValue::F64(a), ParamValue::F64(b)) => assert_eq!(a.to_bits(), b.to_bits()),
            (a, b) => assert_eq!(a, b),
        }
    }
    assert!(param_from_columns("p", "quaternion", None, None, None).is_err());
    assert!(param_from_columns("p", "i64", None, None, None).is_err());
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
        let (kind, owner, name) = scope_key(scope);
        (kind, owner, name.to_owned())
    })
    .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(keys.len(), 6, "two scopes collided on one primary key");
}

#[test]
fn study_catalog_validates_candidates_and_resolves_exact_names() {
    let storage = SqliteStorage::in_memory().unwrap();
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
    let storage = SqliteStorage::in_memory().unwrap();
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
    let storage = SqliteStorage::in_memory().unwrap();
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
    let storage = SqliteStorage::in_memory().unwrap();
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
    let storage = SqliteStorage::in_memory().unwrap();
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
/// impossible to open at all, which is the same class of bug fixed for the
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
        message.contains("must be migrated") && message.contains("SqliteStorage::open"),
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
        let storage =
            SqliteStorage::in_memory_with(SqliteOptions::new().busy_timeout_millis(millis))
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
    let storage = SqliteStorage::in_memory().unwrap();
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
    let storage = SqliteStorage::in_memory().unwrap();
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
    assert_eq!(frozen.intermediates[0], (u64::from(POINTS), vec![-1.0]));
    assert_eq!(
        frozen.intermediates[points - 1],
        (1, vec![-2.0]),
        "an overwrite must not move a report"
    );

    let conn = storage.lock().unwrap();
    let (rows, max_ord): (i64, i64) = conn
        .query_row(
            "SELECT count(*), max(ord) FROM trial_report WHERE trial = ?1",
            [to_i64(trial.get())],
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
    let storage = SqliteStorage::in_memory().unwrap();
    assert_eq!(storage.journal_mode().unwrap(), "memory");
    assert_eq!(storage.path(), None);
}

#[test]
fn options_are_honoured() {
    let clock = Arc::new(atune_core::clock::ManualClock::new(1_234));
    let storage = SqliteStorage::in_memory_with(
        SqliteOptions::new()
            .worker(WorkerId::new(9))
            .clock(clock.clone())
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

fn lifecycle_temp_path(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "atune-sqlite-lifecycle-{tag}-{}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("study.db")
}

#[test]
fn fail_stale_trusts_caller_timing_proof_and_uses_sqlite_finish_time() {
    let clock = Arc::new(atune_core::clock::ManualClock::new(777));
    let storage = SqliteStorage::in_memory_with(SqliteOptions::new().clock(clock)).unwrap();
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
    let storage = SqliteStorage::in_memory().unwrap();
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
        .terminal(TerminalRequest::new(token, TerminalOutcome::Pruned))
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
                to_i64(first_key.trial_id().get()),
                to_i64(first_key.worker().get()),
                to_i64(first_key.epoch()),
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
                to_i64(second_key.trial_id().get()),
                to_i64(second_key.worker().get()),
                to_i64(second_key.epoch()),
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
                    to_i64(key.trial_id().get()),
                    to_i64(key.worker().get()),
                    to_i64(key.epoch()),
                    7_i64,
                    to_i64(replacement.get()),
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
            to_i64(trial.get()),
            to_i64(epoch),
            worker.map(|worker| to_i64(worker.get())),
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
                to_i64(trial.get()),
                to_i64(epoch),
                serde_json::to_string(&TerminalOutcome::Pruned).unwrap(),
                serde_json::to_string(intent).unwrap(),
                serde_json::to_string(&completed).unwrap(),
                to_i64(worker.get()),
            ],
        )
        .unwrap();
}

#[test]
fn v5_migration_preserves_explicit_owner_and_resolves_replacement_once() {
    let storage = SqliteStorage::in_memory().unwrap();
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
            rusqlite::params![99_i64, to_i64(trial.get())],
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
            rusqlite::params![to_i64(trial.get()), 4_i64, 3_i64, to_i64(replacement.get()),],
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
                rusqlite::params![to_i64(trial.get()), 4_i64],
                |row| row.get(0),
            )
            .unwrap(),
            conn.query_row(
                "SELECT worker FROM outbox_replacement
                 WHERE trial = ?1 AND epoch = ?2 AND effect = ?3",
                rusqlite::params![to_i64(trial.get()), 4_i64, 3_i64],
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
    let storage = Arc::new(SqliteStorage::in_memory().unwrap());
    let study = storage
        .create_study(StudyConfig::new("completed-legacy-effect"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    let replacement = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);

    let worker = WorkerId::new(7);
    let epoch = 4;
    let effect_id = 3;
    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::replacement(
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
            [to_i64(trial.get())],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO outbox
                (trial, epoch, phase, terminal, intent, completed_effects, worker)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                to_i64(trial.get()),
                to_i64(epoch),
                "effects",
                serde_json::to_string(&TerminalOutcome::Pruned).unwrap(),
                serde_json::to_string(&intent).unwrap(),
                serde_json::to_string(&legacy_completed).unwrap(),
                to_i64(worker.get()),
            ],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO outbox_replacement
                (trial, epoch, effect, replacement_trial)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                to_i64(trial.get()),
                to_i64(epoch),
                i64::from(effect_id),
                to_i64(replacement.get()),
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
            rusqlite::params![to_i64(trial.get()), to_i64(worker.get()), to_i64(epoch)],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        migrated_completed,
        serde_json::to_string(&vec![effect_key]).unwrap()
    );
    assert_eq!(
        lifecycle.create_replacement(effect_key).unwrap(),
        ReplacementOutcome::AlreadyCreated(atune_core::storage::TrialReservation::from_parts(
            replacement,
        ))
    );

    let trials_before_recovery: i64 = storage
        .lock()
        .unwrap()
        .query_row(
            "SELECT count(*) FROM trial WHERE study = ?1",
            [to_i64(study.get())],
            |row| row.get(0),
        )
        .unwrap();
    let loaded = StudyBuilder::new()
        .storage(storage.clone())
        .load(study)
        .unwrap();
    assert_eq!(
        lifecycle.get_outbox(key).unwrap().unwrap().phase,
        OutboxPhase::Done
    );
    assert_eq!(
        lifecycle.create_replacement(effect_key).unwrap(),
        ReplacementOutcome::AlreadyCreated(atune_core::storage::TrialReservation::from_parts(
            replacement,
        ))
    );
    assert_eq!(
        loaded.trial_count().unwrap(),
        usize::try_from(trials_before_recovery).unwrap()
    );
}

#[test]
fn v5_migration_rejects_completed_replacement_without_legacy_ledger_row() {
    let storage = SqliteStorage::in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("missing-completed-replacement-ledger"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);

    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::replacement(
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
    let storage = SqliteStorage::in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("completed-resume-without-ledger"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    let target = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);

    let worker = WorkerId::new(7);
    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::resume(3, target));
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
        let storage = SqliteStorage::in_memory().unwrap();
        let study = storage
            .create_study(StudyConfig::new(format!("invalid-completed-{case}")))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        install_v5_outbox_tables(&storage);
        let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::replacement(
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
                    to_i64(trial.get()),
                    serde_json::to_string(&TerminalOutcome::Pruned).unwrap(),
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
    let storage = SqliteStorage::in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("missing-legacy-owner"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    install_v5_outbox_tables(&storage);
    {
        let conn = storage.lock().unwrap();
        conn.execute(
            "UPDATE trial SET worker = ?1 WHERE id = ?2",
            rusqlite::params![41_i64, to_i64(trial.get())],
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
    let storage = SqliteStorage::in_memory().unwrap();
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
                rusqlite::params![to_i64(trial.get()), worker, 4_i64],
            )
            .unwrap();
        }
        conn.execute(
            "INSERT INTO outbox_replacement
                (trial, epoch, effect, replacement_trial)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![to_i64(trial.get()), 4_i64, 3_i64, to_i64(replacement.get()),],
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
    let path = lifecycle_temp_path("reopen");
    let (study, trial, token) = {
        let storage = SqliteStorage::open(&path).unwrap();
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

    let reopened = SqliteStorage::open(&path).unwrap();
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
    assert_eq!(
        reopened
            .sync(study, atune_core::storage::Cursor::BEGIN)
            .unwrap()
            .0
            .len(),
        1
    );

    let metadata: (Option<i64>, i64, i64) = {
        let conn = reopened.lock().unwrap();
        conn.query_row(
            "SELECT owner, epoch, heartbeat_seq FROM trial_lifecycle WHERE trial = ?1",
            [to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap()
    };
    assert_eq!(metadata, (None, 1, 2));
    drop(reopened);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn lifecycle_constraints_persist_arity_and_blob_across_reopen() {
    let path = lifecycle_temp_path("constraints");
    let (study, trial, scope, blob) = {
        let storage = SqliteStorage::open(&path).unwrap();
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
        let scope = constraint_scope(study, trial);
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
                [to_i64(study.get())],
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
        assert_eq!(
            storage.get_state(scope.clone()).unwrap(),
            Some(blob.clone())
        );
        let arity: i64 = storage
            .lock()
            .unwrap()
            .query_row(
                "SELECT constraint_arity FROM study_lifecycle WHERE study = ?1",
                [to_i64(study.get())],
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
        assert_eq!(
            storage.get_state(scope.clone()).unwrap(),
            Some(blob.clone())
        );
        (study, trial, scope, blob)
    };

    let reopened = SqliteStorage::open(&path).unwrap();
    let stored = reopened.get_state(scope).unwrap().unwrap();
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
            [to_i64(study.get())],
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
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn lifecycle_budget_and_claim_races_use_separate_handles() {
    const HANDLES: usize = 8;
    const LIMIT: u64 = 5;

    let path = lifecycle_temp_path("race");
    let creator = SqliteStorage::open(&path).unwrap();
    let study = creator
        .create_study(StudyConfig::new("lifecycle-race"))
        .unwrap();
    drop(creator);

    let barrier = Arc::new(Barrier::new(HANDLES));
    let mut handles = Vec::new();
    for worker in 0..HANDLES as u64 {
        let path = path.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let storage = SqliteStorage::with_options(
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
    let storage = SqliteStorage::open(&path).unwrap();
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
        claimers.push(std::thread::spawn(move || {
            let storage = SqliteStorage::with_options(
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
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
