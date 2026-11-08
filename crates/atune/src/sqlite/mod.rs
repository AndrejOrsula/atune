//! The `SQLite` [`Storage`] backend — see [`SqliteStorage`].
//!
//! # Where it lives, and why
//!
//! In the **facade**, behind the `sqlite` feature — not in `atune_core`, for
//! exactly the reason CMA-ES is not: `rusqlite`
//! with the `bundled` feature compiles the `SQLite` amalgamation from C source
//! through `cc`, which is by a wide margin the heaviest edge in the graph and
//! could never build for `wasm32-unknown-unknown`. Keeping it here means
//! `atune_core` never gains a `rusqlite` edge *in any feature combination*, so
//! the wasm gate stays green by construction rather than by inspection.
//!
//! `bundled` is not a convenience: it means a build needs a C compiler but
//! **no system libsqlite3**, so every machine in a cluster runs the identical
//! `SQLite` and a study file cannot become unreadable because a node shipped an
//! older library.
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
//! The journal is the HPC path (a SLURM array against one file on NFS, where a
//! database's locking would be exactly the wrong tool). This is the
//! **many-worker single-host, long-study, tooling-query** path ([choosing
//! one](https://andrejorsula.github.io/atune/latest/concepts/storage/)):
//! reads stay cheap as a study grows past the
//! point where replaying an append-only log does not, and the study is a
//! database anything can query.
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
//! Tables: `study`, `trial`, `trial_param`, `trial_value`, `trial_report`,
//! `trial_report_value`, `study_param` (the study-wide distribution
//! compatibility gate), `state` (typed [`StateBlob`] side-channels) and
//! `atune_meta`, plus the private lifecycle tables `trial_lifecycle`,
//! `study_lifecycle`, `outbox` and `outbox_replacement` (trial ownership and
//! the terminal-finalization outbox), which are not a query surface. A trial is
//! a row per parameter and a row per objective value
//! rather than one opaque blob, which is the whole point of choosing a database
//! over the journal: the questions a person actually asks are one `SELECT`.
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
//! **`AND value IS NOT NULL` is not decoration.** A `NULL` `value` means the
//! companion `value_tag` column holds the real number (next section), and
//! `SQLite` sorts `NULL` *first* under `ASC` — so an ordering that does not
//! exclude it reports a diverged `NaN` trial as the study's best. Every query
//! that **orders or compares** `value` must exclude the tagged rows; a query
//! that merely *displays* a value should read `coalesce(value, value_tag)`
//! instead, exactly as the learning-curve query above does. The same holds for
//! `trial_value.value`, `trial_report_value.value` and `trial_param.num`.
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
//! This matters because a diverged RL trial reporting `NaN` is a real
//! observation the model must keep (`Storage::report` stores values verbatim),
//! and because the journal once shipped a bug where floats came back 1 ULP off.
//!
//! **What that costs a query.** A `NULL` in a `value`/`num` column is never
//! "no value" — it always means the tag column beside it holds the real one.
//! So `ORDER BY value`, `MIN(value)`, `value < x` and every other *ordering or
//! comparison* must carry `AND value IS NOT NULL`, because `SQLite` sorts
//! `NULL` first under `ASC` and would otherwise crown a `NaN` trial the best of
//! the study. Reading a value for *display* wants `coalesce(value, tag)`.
//!
//! **The one exception**, stated because it is a choice rather than an
//! accident: a `NaN`'s *payload and sign bit* are not preserved — every `NaN`
//! reads back as `f64::NAN`. The journal backend behaves identically (it writes
//! the JSON string `"NaN"`), no atune API can observe a payload, and two
//! interchangeable backends are worth more than a bit pattern nothing reads.
//! Everything that is not a `NaN` round-trips bit for bit.
//!
//! # Concurrency
//!
//! Workers coordinate only through storage, so the two invariants that decide
//! whether that is safe are implemented in SQL rather than in the process:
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
//! **Opening is itself contended, and that is the case that matters.** The
//! headline shape here is *N* workers launched at once against a study path
//! that does not exist yet, so *N* handles race to create one file. Two things
//! make that safe, and neither is free:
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
//! WAL is a shared-memory protocol and does **not** work over NFS — that is the
//! journal backend's job, and the reason both exist.
//!
//! # Schema versioning
//!
//! The version lives in `PRAGMA user_version` (mirrored into `atune_meta` for a
//! human). [`open`](SqliteStorage::try_new) migrates an older database forward in
//! place and **refuses** a newer one with a message naming both versions —
//! never a silent misparse, which for a storage backend is the one unacceptable
//! failure. [`SqliteStorage::schema_version`] answers the question without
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
//! An **up-to-date** database is opened with no write at all: the ladder takes
//! no lock, stamps nothing, and does not touch `atune_meta`. That is what lets
//! [`open_read_only`](SqliteStorage::try_new_read_only) — and, on a `chmod 444`
//! study file, even [`open`](SqliteStorage::try_new) — read a study the process
//! cannot write, the same way [`JournalStorage::try_new_read_only`] serves
//! `atune best`/`trials`/`export`. A read-only *directory* is a different
//! matter and remains the journal backend's case: see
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
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::finalization::{
    FinalizationWriteKind, finalization_scope, plan_finalization_acquire,
    plan_finalization_release, plan_finalization_renew, read_finalization_observation,
};
use atune_core::storage::lifecycle::{LifecyclePlan, LifecycleRequest, plan_lifecycle};
use atune_core::storage::{
    AbandonRequest, AtomicImportStorage, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest,
    FencedMutation, FencedMutationRequest, FinalizationAcquireRequest, FinalizationIntent,
    FinalizationObservation, FinalizationToken, FinalizedStateRequest, LeaseObservation,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxKey, OutboxPage,
    OutboxPageRequest, OutboxPhase, OutboxRecord, RenewRequest, ReplacementOutcome,
    ReservationOutcome, ReserveAndCreateRequest, Scope, SnapshotRequest, StateBlob, Storage,
    StorageSnapshot, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage,
    TerminalOutcome, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
    replacement_scope,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use lifecycle::{
    advance_outbox_tx, fenced_mutate_tx, fenced_params, finalization_blob,
    lifecycle_effect_targets, lifecycle_entry, lifecycle_facts, lifecycle_seen, lifecycle_states,
    next_trial_id, put_constraints, put_param_batch, put_report, put_state_row,
    reserve_lifecycle_trial_tx, terminal_with_intent_tx, token_matches, trial_state_row,
    validate_finalization_write,
};
use outbox::{find_effect, list_outbox_page_tx};
use rusqlite::OptionalExtension;
use std::collections::BTreeMap;
use std::path::PathBuf;

use capability::{
    TrialLock, bump_seq, put_param, put_values, recorded_distribution, study_row, touch,
    unsupported,
};
