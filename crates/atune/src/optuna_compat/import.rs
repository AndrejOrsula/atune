//! Optuna journal-file **import** — the reader half of `optuna-compat`.
//!
//! Replays an Optuna [`JournalStorage`](https://optuna.readthedocs.io/en/stable/reference/storages.html#optuna.storages.JournalStorage) op log into any atune
//! [`Storage`](atune_core::storage::Storage), through its atomic import capability.
//! Where [`export_study`](super::export_study) writes the log, this reads it: a
//! study produced by `optuna.optimize` or `study.add_trial` becomes an atune
//! study that `atune best`/`trials`/`report` — and a resumed `atune run` — can
//! use.
//!
//! Verified against Optuna 5.0.0 and rustuna 0.1.1 journal fixtures.
//! Constraint vectors use system attr `constraints`; named `constraints:<key>`
//! entries override matching list indices, as in Optuna 5. Numeric keys (ASCII
//! unsigned decimals of any length) sort by value, with lexical ties; remaining
//! keys sort lexically after them. Every non-empty constraint declaration in a
//! study must have the same key set. The old user attr `atune:constraints` is a
//! read alias, used only when no system constraints are declared.
//! rustuna's `*_attr_str` maps retain user strings and parse decimal constraints;
//! their companion dummy attrs are ignored. Op 10 `DISCARD_TRIALS` is validated,
//! skipped and counted, keeping trials visible like Optuna 5/default rustuna.
//! Empty parameter names return typed `Error::Incompatible` before publication.
//!
//! # The two shapes of `CREATE_TRIAL` this unifies
//!
//! A journal frames one trial in one of two ways under op code `4`, and the
//! importer accepts both:
//!
//! - **the granular form** that `optuna.optimize` writes — an *empty*
//!   `CREATE_TRIAL` (study id + start time, no state or params), followed by a
//!   stream of ops keyed by `trial_id`: `SET_TRIAL_PARAM` (5),
//!   `SET_TRIAL_INTERMEDIATE_VALUE` (7), `SET_TRIAL_USER_ATTR` (8), closed by
//!   `SET_TRIAL_STATE_VALUES` (6);
//! - **the template form** that `study.add_trial` — and atune's own
//!   [`export_study`](super::export_study) — writes: a single `CREATE_TRIAL`
//!   carrying the whole trial (`state`, `value`/`values`, `distributions`,
//!   `params`, `user_attrs`, `intermediate_values`).
//!
//! The form is detected structurally: a `CREATE_TRIAL` carrying any of `state`,
//! `params` or `distributions` is the template form; otherwise it is the empty
//! granular one and is populated by the later `trial_id`-keyed ops.
//!
//! # Reconstruction uses the atomic import capability
//!
//! Import never assembles a trial from partially successful raw CRUD calls.
//! It first stages and semantically validates the complete source model, then
//! submits one [`ImportBatch`](atune_core::storage::ImportBatch) to
//! [`AtomicImportStorage`](atune_core::storage::AtomicImportStorage). The
//! backend owns the one-commit publication boundary; a backend without that
//! capability is rejected as unsupported.
//!
//! # What cannot round-trip losslessly
//!
//! Typed semantic incompatibilities are counted in the returned
//! [`ImportReport`] with a human-readable note. Malformed source data and
//! backend failures abort the import; they are never converted into a lossy
//! success.
//!
//! - **Timestamps are import-time.** Optuna's `datetime_start` /
//!   `datetime_complete` are not settable through the `Storage` seam
//!   (`create_trial` stamps its own clock), so an imported trial carries the
//!   time it was imported, not the time Optuna ran it.
//! - **Optuna `RUNNING`/`WAITING` trials import unfinished** (left `Paused`
//!   with their params and any partial curve). Pausing is the lifecycle-safe
//!   representation: it never leaves an importer-owned `Running` lease.
//!   Optuna's paused-as-`RUNNING` convention is therefore unrecoverable —
//!   atune's own `Paused` was exported as `RUNNING` and cannot be told apart
//!   from a genuinely running trial.
//! - **Sampler/scheduler system attrs** (op 3 `SET_STUDY_SYSTEM_ATTR`, op 9
//!   `SET_TRIAL_SYSTEM_ATTR`, and template `system_attrs`) are skipped apart
//!   from trial constraints:
//!   atune keeps that state as typed [`StateBlob`](atune_core::storage::StateBlob)s,
//!   not a pickled junk drawer, and a foreign sampler's state has no home here.
//! - **Reserved trial fields** atune exports for provenance —
//!   `atune:retries` / `atune:worker` / `atune:parent_trial_id` — have no
//!   `Storage` writer (they are reserved on [`FrozenTrial`](atune_core::trial::FrozenTrial))
//!   and are dropped, as is the multi-seed replicate fan
//!   (`atune:tune_replicates` / `atune:test_replicates`), which is a per-trial
//!   state-blob side channel out of scope for this import. Constraint vectors
//!   (system attrs or the legacy `atune:constraints` alias) restore typed state.
//! - **User attrs** round-trip as portable JSON at study and trial scope.
//!   `atune:` is reserved for bridge-generated provenance; known keys are
//!   interpreted as above and unknown reserved keys are reported as semantic
//!   incompatibilities rather than admitted into user metadata.
//!
//! # Non-finite floats
//!
//! Python's `json` writes the bare tokens `NaN` / `Infinity` / `-Infinity` for
//! non-finite floats (atune's own [`export`](super::export_study) does too), and
//! `serde_json` rejects them by default. The importer sanitizes those bare
//! tokens — **only outside JSON strings** — to quoted sentinels before parsing
//! and maps them back when reading a numeric field, so a diverged `NaN`/`±inf`
//! objective value survives an atune → export → import round trip verbatim.
// Optuna interop uses converters only.

mod constraints;
mod importer;
mod input;
mod model;

pub use importer::{
    DEFAULT_IMPORT_MAX_LINE_BYTES, DEFAULT_IMPORT_MAX_MODEL_ENTRIES, DEFAULT_IMPORT_MAX_OPERATIONS,
    DEFAULT_IMPORT_MAX_SOURCE_BYTES, ImportOptions, ImportReport, import_journal,
    import_journal_with_options,
};
#[cfg(test)]
mod tests;
