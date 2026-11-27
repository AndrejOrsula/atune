//! The `SQLite` [`Storage`] backend — see [`SqliteStorage`].
//!
//! <a id="where-it-lives-and-why"></a>
//!
//! # Feature and platform support
//!
//! Enable the `sqlite` feature on `atune` to use this backend. Bundled
//! `rusqlite` compiles `SQLite` from C source, so the backend stays outside
//! `atune_core` and is unavailable on `wasm32-unknown-unknown`. This leaves
//! `atune_core` buildable for that target with every feature combination.
//!
//! # Which backend to reach for
//!
//! | | [`MemStorage`](atune_core::storage::MemStorage) | [`JournalStorage`](atune_core::storage::JournalStorage) | [`SqliteStorage`] |
//! |---|---|---|---|
//! | Survives the process | no | yes | yes |
//! | Many workers | threads | **processes, on a shared filesystem** | **processes, one host** |
//! | Reads | a lock | replay the log | indexed SQL |
//! | Ad-hoc queries | none | `grep` | **`SELECT`** |
//!
//! Use the journal for process-shared studies on filesystems such as NFS. Use
//! `SQLite` for many workers on one host, long studies, or tools that query data
//! with SQL ([choosing
//! one](https://andrejorsula.github.io/atune/latest/concepts/storage/)). Its
//! indexed reads avoid replaying a growing append-only log.
//!
//! ```
//! use atune::storage::{SqliteStorage, Storage};
//! use atune::study::StudyConfig;
//! use atune::trial::TrialState;
//!
//! let storage = SqliteStorage::try_new_in_memory()?;
//! let study = storage.create_study(StudyConfig::new("demo").with_seed(7))?;
//! let trial = storage.create_trial(study, None)?;
//!
//! assert!(storage.try_transition(trial.id, TrialState::Waiting, TrialState::Running)?);
//! storage.set_values(trial.id, &[0.25])?;
//! assert!(storage.try_transition(trial.id, TrialState::Running, TrialState::Complete)?);
//!
//! assert_eq!(storage.get_trial(trial.id)?.objective_value(), Some(&[0.25][..]));
//! # Ok::<(), atune::Error>(())
//! ```
//!
//! # The schema, and querying it by hand
//!
//! The queryable tables are `study`, `trial`, `trial_param`, `trial_value`, `trial_report`,
//! `trial_report_value`, `study_param` (study-wide parameter distributions),
//! `state` (typed [`StateBlob`] side channels) and
//! `atune_meta`, plus the private lifecycle tables `trial_lifecycle`,
//! `study_lifecycle`, `outbox` and `outbox_replacement` store trial ownership
//! and terminal-finalization state; they are internal tables. Parameters and
//! objective values use separate rows, so SQL clients can query them directly.
//!
//! ```sql
//! -- the ten best completed trials of a minimizing study
//! SELECT number, value FROM trial_overview
//!   WHERE study_name = 'my-study' AND state = 'complete' AND value IS NOT NULL
//!   ORDER BY value ASC LIMIT 10;
//!
//! -- what a trial was actually evaluated at
//! SELECT name, kind, coalesce(num, int_value, num_tag) AS value, label
//!   FROM trial_param WHERE trial = 42 ORDER BY name;
//!
//! -- the learning curve a scheduler pruned on (first objective)
//! SELECT r.step, coalesce(v.value, v.tag) AS value FROM trial_report r
//!   JOIN trial_report_value v ON v.trial = r.trial AND v.ord = r.ord
//!   WHERE r.trial = 42 AND v.idx = 0 ORDER BY r.ord;
//! ```
//!
//! The `trial_overview` view joins a trial to its study and its first objective
//! value, which is the shape a dashboard wants.
//!
//! `trial_overview` left-joins `trial_value`. When no objective value was
//! recorded, both `value` and `value_tag` are `NULL`; this view does not infer a
//! pruned trial's value from its last intermediate report. A tagged float also
//! has a `NULL` `value` (see the next section). Since `SQLite` sorts `NULL` first
//! under `ASC`, filter with `value IS NOT NULL` when ordering or comparing
//! values. For display, use `coalesce(value, value_tag)`.
//!
//! # Floats
//!
//! A `REAL` column is an IEEE-754 double and round-trips every finite value —
//! and both infinities — **bit for bit**; the tests measure that rather than
//! assume it, over a 20 000-value bit-pattern sweep. Two values a `REAL` column
//! provably cannot carry travel in a companion tag column instead, with the
//! `REAL` left `NULL`:
//!
//! | Value | `value` | `tag` | Why |
//! |---|---|---|---|
//! | anything finite, `±inf` | the number | `NULL` | `REAL` is exact |
//! | `NaN` | `NULL` | `'NaN'` | `SQLite` stores a bound `NaN` as `NULL` |
//! | `-0.0` | `NULL` | `'-0'` | `SQLite`'s store-a-whole-float-as-an-integer optimization drops the sign |
//!
//! In `trial_value` and `trial_report_value`, the schema requires exactly one of
//! `value` and `tag` to be non-`NULL`. A `NULL` `value` in these tables therefore
//! means a tagged float. This rule does not apply to `trial_param.num`. Integer,
//! categorical, and boolean parameters store values in `int_value`, leaving
//! `num` and `num_tag` `NULL`.
//!
//! A `NaN`'s *payload and sign bit* are not preserved; every `NaN` reads back as
//! `f64::NAN`. The journal backend behaves the same way, writing the JSON string
//! `"NaN"`. No atune API can observe the payload. All other values round-trip
//! bit for bit.
//!
//! # Concurrency
//!
//! Workers coordinate through storage. `SQLite` transactions enforce contiguous
//! trial numbers and atomic state transitions:
//!
//! - **Contiguous, race-safe trial numbers.** Every mutation runs inside a
//!   `BEGIN IMMEDIATE` transaction, which takes `SQLite`'s write lock *up front*.
//!   `create_trial` therefore reads `study.next_number`, writes the trial and
//!   bumps the counter with no window in between — there is no application-side
//!   counter and no `AUTOINCREMENT` that could leave a gap. *N* processes
//!   creating *M* trials each observe exactly `0..N*M`, once each.
//! - **A lost race is `Ok(false)`.** `try_transition` ends in a conditional
//!   `UPDATE trial SET state = ? WHERE id = ? AND state = ?`, and the affected
//!   **row count** is the boolean. Exactly one of *N* contenders sees `1`.
//!
//! The connection opens in **WAL** mode (readers never block the writer, which
//! is what makes `atune top` and a dashboard free) with a **5 s
//! `busy_timeout`** ([`SqliteOptions::busy_timeout_millis`]), so a worker that
//! meets the write lock *waits* instead of failing. `SQLITE_BUSY` therefore
//! never surfaces as a lost race; if the timeout is genuinely exceeded it is an
//! [`Error::Storage`], which is what it is.
//!
//! Opening also handles contention when multiple workers create a new study at
//! once. Two measures serialize that initialization:
//!
//! - the busy handler is installed **before** any statement that can meet a
//!   lock, and the rollback-journal → WAL conversion — which needs an exclusive
//!   lock and for which `SQLite` does *not* reliably call the busy handler — is
//!   retried by hand against the same deadline, accepting immediately if another
//!   handle got there first;
//! - the migration ladder reads `PRAGMA user_version` **inside** the
//!   `BEGIN IMMEDIATE` transaction that applies it, so of *N* handles that all
//!   saw an empty file, exactly one builds the schema and the rest see the
//!   finished version and do nothing.
//!
//! WAL uses shared memory and does not work over NFS. Use the journal backend
//! for that case.
//!
//! # Schema versioning
//!
//! The version lives in `PRAGMA user_version` (mirrored into `atune_meta` for a
//! human). [`open`](SqliteStorage::try_new) migrates an older database forward in
//! place and refuses a newer one with a message naming both versions.
//! [`SqliteStorage::schema_version`] answers the question without
//! opening the study.
//!
//! Schema v8 retains an optional objective vector for pruned trials in the
//! existing `trial_value` table, atomically with the terminal state and outbox
//! intent. Pruning without values still leaves `FrozenTrial.values` as
//! `None` and preserves intermediate reports. The v7-to-v8 rung changes only
//! the version stamp: v7 builds refuse v8 files instead of dropping those values.
//! Close older handles before opening a database for migration. Migration cannot
//! recover objective values discarded by older builds.
//!
//! An up-to-date database is opened without writing: the ladder takes
//! no lock, stamps nothing, and does not touch `atune_meta`. That is what lets
//! [`open_read_only`](SqliteStorage::try_new_read_only) — and, on a `chmod 444`
//! study file, even [`open`](SqliteStorage::try_new) — read a study the process
//! cannot write, the same way [`JournalStorage::try_new_read_only`] serves
//! `atune best`/`trials`/`export`. A read-only directory is different; see
//! [`open_read_only`](SqliteStorage::try_new_read_only) for why `SQLite` itself
//! forbids it.
//!
//! [`JournalStorage::try_new_read_only`]: atune_core::storage::JournalStorage::try_new_read_only

mod capability;
mod connection;
mod crud;
mod encode;
mod import;
mod lifecycle;
mod lifecycle_impl;
mod outbox;
#[cfg(test)]
mod paging_tests;
mod read;
mod schema;
mod snapshot;
mod sqlite_storage;
#[cfg(test)]
mod tests;

pub use schema::SCHEMA_VERSION;
pub use sqlite_storage::{
    DEFAULT_BUSY_TIMEOUT_MILLIS, MAX_BUSY_TIMEOUT_MILLIS, SqliteOptions, SqliteStorage,
};

use atune_core::attrs::UserAttrs;
use atune_core::clock::Clock;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::storage::finalization::{
    FinalizationWriteKind, finalization_scope, plan_finalization_acquire,
    plan_finalization_release, plan_finalization_renew, read_finalization_observation,
};
use atune_core::storage::lifecycle::{LifecyclePlan, LifecycleRequest, plan_lifecycle};
use atune_core::storage::{
    AbandonRequest, AtomicImportStorage, ClaimRequest, Cursor, FailStaleRequest,
    FencedMutationRequest, FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation,
    FinalizationToken, FinalizedStateRequest, LeaseObservation, OutboxAdvanceRequest, OutboxEffect,
    OutboxEffectCompletion, OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase, OutboxRecord,
    RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest, Scope,
    SnapshotRequest, StateBlob, Storage, StorageSnapshot, StudyCatalog, StudyCreateOutcome,
    StudyLoadOutcome, StudySummary, SyncPage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken, TrialReservation, replacement_scope,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};
use lifecycle::{
    advance_outbox_tx, fenced_mutate_tx, finalization_blob, lifecycle_effect_targets,
    lifecycle_entry, lifecycle_facts, lifecycle_seen, lifecycle_states, next_trial_id,
    put_state_row, reserve_lifecycle_trial_tx, token_matches, trial_state_row,
    validate_finalization_write,
};
use outbox::{find_effect, list_outbox_page_tx};
use rusqlite::OptionalExtension;
use std::path::PathBuf;

use capability::{
    TrialLock, bump_seq, put_param, put_values, recorded_distribution, study_row, touch,
    unsupported,
};
