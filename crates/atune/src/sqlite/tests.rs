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
    reason = "tests may panic and compare exact constants"
)]

use super::encode::{
    TAG_NAN, TAG_NEG_ZERO, join_f64, param_columns, param_from_columns, scope_key, seq_bound,
    split_f64, state_from_text, state_text, to_i64, to_u64,
};
use super::schema::SCHEMA_VERSION;
use super::{MAX_BUSY_TIMEOUT_MILLIS, SqliteOptions, SqliteStorage};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId};
use atune_core::space::ParamValue;
use atune_core::storage::{Scope, Storage};
use atune_core::study::StudyConfig;
use atune_core::trial::TrialState;
use rusqlite::Connection;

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
    let clock = std::sync::Arc::new(atune_core::clock::ManualClock::new(1_234));
    let storage = SqliteStorage::in_memory_with(
        SqliteOptions::new()
            .worker(atune_core::id::WorkerId::new(9))
            .clock(clock.clone())
            .busy_timeout_millis(250),
    )
    .unwrap();
    assert_eq!(storage.worker(), atune_core::id::WorkerId::new(9));

    let study = storage.create_study(StudyConfig::new("clocked")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    assert_eq!(trial.created_at_millis, 1_234);

    clock.advance(66);
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Failed)
        .unwrap();
    let frozen = storage.get_trial(trial.id).unwrap();
    assert_eq!(frozen.finished_at_millis, Some(1_300));
    assert_eq!(frozen.worker, Some(atune_core::id::WorkerId::new(9)));
}
