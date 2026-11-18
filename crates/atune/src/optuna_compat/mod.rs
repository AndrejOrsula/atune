//! Optuna journal-file interop — a GUI with zero GUI code.
//!
//! The `optuna-compat` feature ([interoperate with
//! Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)) is a two-way bridge to
//! Optuna's **journal file**: the append-only op-code log that
//! [`optuna.storages.JournalStorage`](https://optuna.readthedocs.io) reads and
//! writes.
//!
//! - [`export_study`] is the **writer** half: it turns an atune study
//!   into an Optuna journal file, so an existing `optuna-dashboard` (or
//!   `optuna.load_study`, the whole Optuna viz stack) opens an atune study
//!   directly — the first real study is viewable without atune shipping a single
//!   line of dashboard code.
//! - The **reader** half is [the `import_journal`
//!   function](crate::optuna_compat::import_journal): it replays an Optuna
//!   journal op log into an atune [storage backend](crate::Storage) with the
//!   additive atomic-import capability, so a
//!   study produced by `optuna.optimize` (or `study.add_trial`) can be read,
//!   resumed and tuned by atune (`atune import`). Backends without that
//!  capability are rejected before mutation. It closes.
//!
//! ```no_run
//! use atune::optuna_compat;
//! use atune::study::Study;
//! # fn demo(study: &Study) -> Result<(), Box<dyn std::error::Error>> {
//! let mut file = std::fs::File::create("study.optuna.log")?;
//! optuna_compat::export_study(study, &mut file)?;
//! // $ optuna-dashboard study.optuna.log
//! # Ok(())
//! # }
//! ```
//!
//! The other writer — the RDB-sqlite writer `export_study_rdb` (`atune export
//! --optuna-rdb`) — ships behind the `optuna-rdb` feature (`= ["optuna-compat",
//! "sqlite"]`): it writes Optuna's *relational* on-disk form (the `sqlite:///…`
//! `RDBStorage` database) instead of the journal, mirrored from Optuna 5.0.0's
//! own schema. Its exact
//! mapping lives on the (feature-gated) `rdb` module.
//!
//! # The op log this writes
//!
//! One JSON object per line, `separators=(",", ":")`, exactly as Optuna's
//! `JournalFileBackend` frames it. The whole study is:
//!
//! 1. one `CREATE_STUDY` op (op code 0) carrying the study name and directions;
//! 2. `SET_STUDY_USER_ATTR` ops (op code 2) preserving user JSON plus provenance
//!    (the atune seed, resource unit, metric names and — if the study fans —
//!    its multi-seed protocol);
//! 3. one `CREATE_TRIAL` op (op code 4) per trial, in trial-number order,
//!    carrying its state, value(s), distributions, params, user attrs and
//!    intermediate values in a single "template trial" record (the same shape
//!    `optuna.study.Study.add_trial` writes).
//!
//! Writing each trial as one template `CREATE_TRIAL` — rather than a
//! `CREATE_TRIAL` + per-param `SET_TRIAL_PARAM` stream — is deliberate: Optuna's
//! `SET_TRIAL_PARAM` replay runs a *cross-trial* distribution-compatibility check
//! and silently drops a param whose distribution "disagrees" with an earlier
//! trial's. atune keeps a distribution **per trial** (a define-by-run space may
//! drift), so the template form preserves every trial's own recorded
//! distribution verbatim.
//!
//! # The exact mapping
//!
//! The guide's [what does not survive the round trip](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)
//! is the reader-facing summary; this is the table it is drawn from.
//!
//! **Distributions** (the `distribution_to_json` shape Optuna stores):
//!
//! | atune | Optuna |
//! |---|---|
//! | `Float { log, step }` | `FloatDistribution` (`log`/`step` preserved) |
//! | `Int { log, step }` | `IntDistribution` (`log`/`step` preserved) |
//! | `Cat` | `CategoricalDistribution` of the typed payloads; labels when two payloads are equal in Python |
//! | `Bool` | `CategoricalDistribution([false, true])` |
//!
//! **Trial states** — `Waiting→WAITING`, `Running→RUNNING`, `Complete→COMPLETE`,
//! `Pruned→PRUNED`, `Failed→FAIL`. atune's `Paused` has no Optuna equivalent and
//! maps to `RUNNING` (it carries partial results a dashboard should show). A
//! **pruned** trial's value is its last intermediate value — atune's
//! [`FrozenTrial::objective_value`](atune_core::trial::FrozenTrial::objective_value)
//! already applies that rule, which is also exactly what Optuna's `tell` does.
//!
//! **Intermediate values** are keyed by step. Optuna stores one float per step,
//! so a single-objective curve maps exactly; for a multi-objective study only the
//! first objective's curve is written to `intermediate_values` (Optuna has no
//! multi-objective intermediates), and nothing is lost that the aggregate value
//! does not already carry.
//!
//! **Timestamps** use UTC-aware journal strings ending in `+00:00`, with six
//! fractional digits. RDB stores naive UTC; Optuna 5 loads both as local naive
//! datetimes representing the original instant.
//!
//! **Directions** map straight across (`Minimize→MINIMIZE`, `Maximize→MAXIMIZE`),
//! single- or multi-objective.
//!
//! **Constraints** export as the system attr `constraints`, a list of floats.
//! Per-replicate constraints stay in their existing fan user-attr payloads.
//!
//! **User metadata and other typed side-tables share `user_attrs`.** User-owned JSON
//! is preserved under its original keys. atune records data Optuna's
//! model has no field for; the export flattens it into a trial's Optuna
//! `user_attrs` under `atune:`-prefixed keys:
//!
//! - the **multi-seed fan** — per-seed sub-results have no Optuna equivalent
//!   (the trial *value* is the [`atune_core::seed_protocol::Aggregate`] over the fan, and that is what
//!   Optuna sees). The per-seed tune replicates
//!   (and, once the re-evaluation stage has run, the held-out test replicates),
//!   each with its seed, value(s) and own intermediate curve, are flattened into
//!   `atune:tune_replicates` / `atune:test_replicates`;
//! - a **failed trial's error text** (Optuna's `FrozenTrial` has no error field)
//!   → `atune:error`;
//! - retry count, worker id, fork parent → `atune:retries` / `atune:worker` /
//!   `atune:parent_trial_id` when set.
//!
//! # What cannot round-trip losslessly (reported honestly)
//!
//! - **`Paused`** collapses to `RUNNING` (Optuna has no paused state).
//! - **Multi-objective intermediate values** keep only objective 0's curve.
//! - **A stepped distribution's `high`** may be adjusted differently by atune and
//!   by Optuna when the range is not an exact multiple of the step (each snaps to
//!   its own grid); grid-aligned ranges agree.
//! - **The per-seed fan** lands in `user_attrs`, not as first-class Optuna trials
//!   — Optuna has no multi-seed concept to receive it.

mod datetime;
mod export;
mod import;
mod json;
mod mapping;
#[cfg(feature = "optuna-rdb")]
mod rdb;

pub use export::{
    ExportTrial, export_reader, export_study, write_journal, write_journal_with_attrs,
};
#[cfg(feature = "optuna-rdb")]
use export::{study_user_attrs, trial_system_attrs, trial_user_attrs, validate_export_attrs};
pub use import::{
    DEFAULT_IMPORT_MAX_LINE_BYTES, DEFAULT_IMPORT_MAX_MODEL_ENTRIES, DEFAULT_IMPORT_MAX_OPERATIONS,
    DEFAULT_IMPORT_MAX_SOURCE_BYTES, ImportOptions, ImportReport, import_journal,
    import_journal_with_options,
};
pub use mapping::EXPORT_WORKER_ID;
#[cfg(feature = "optuna-rdb")]
pub use rdb::{export_reader_rdb, export_study_rdb};

#[cfg(test)]
mod tests;
