//! Optuna **RDB-sqlite** interop — the export half of `optuna-compat`'s second
//! format (decisions /).
//!
//! Where [`export_study`](super::export_study) writes Optuna's append-only
//! *journal* file, [`export_study_rdb`] writes Optuna's other on-disk form: the
//! **relational** database that
//! [`optuna.storages.RDBStorage`](https://optuna.readthedocs.io) reads and writes
//! over a `sqlite:///…` URL. That is the store `optuna-dashboard <file.db>` and
//! `optuna.load_study(storage="sqlite:///<file.db>")` open directly — so an atune
//! study drops into the whole Optuna viz/analysis stack with zero atune GUI code,
//! now over the format most Optuna users actually have on disk.
//!
//! ```no_run
//! use atune::optuna_compat;
//! use atune::study::Study;
//! # fn demo(study: &Study) -> Result<(), Box<dyn std::error::Error>> {
//! optuna_compat::export_study_rdb(study, std::path::Path::new("study.db"))?;
//! // $ optuna-dashboard sqlite:///study.db
//! # Ok(())
//! # }
//! ```
//!
//! # The schema is Optuna's, byte-for-byte
//!
//! The 13 tables below are **mirrored from what Optuna 5.0.0 actually writes**,
//! not invented (a hard rule — the DDL was dumped off a
//! real Optuna sqlite study and reproduced here so Optuna's own loader accepts the
//! file):
//!
//! `alembic_version`, `version_info`, `studies`, `study_directions`,
//! `study_user_attributes`, `study_system_attributes`, `trials`, `trial_params`,
//! `trial_values`, `trial_intermediate_values`, `trial_user_attributes`,
//! `trial_system_attributes`, `trial_heartbeats`.
//!
//! Two version stamps are what make Optuna load the file without trying to
//! migrate it: `version_info.schema_version = 12` / `library_version = '5.0.0'`,
//! and `alembic_version.version_num = 'v3.2.0.a'` — again copied from Optuna
//! 5.0.0's own output. Optuna 5.1.0's loader accepts this schema and baseline
//! stamp; the real-Optuna interoperability test checks that read path. Bump these only
//! against a freshly dumped newer Optuna and a deliberate compatibility change.
//!
//! # The exact mapping
//!
//! Everything load-bearing is **shared with the journal export** rather than
//! re-derived — the two writers cannot drift because they call the same helpers:
//!
//! - **Distributions** — [`distribution_json`](super::mapping::distribution_json)
//!   builds the very string the journal stores, here written verbatim (unescaped)
//!   into `trial_params.distribution_json`.
//! - **A param's internal value** — [`internal_repr`](super::mapping::internal_repr)
//!   is Optuna's `param_value_internal` float: `Float`→identity, `Int`→`as f64`,
//!   `Cat`→choice index, `Bool`→`0.0`/`1.0`. It lands in `trial_params.param_value`.
//! - **Directions / states** — the enum *names* Optuna's RDB stores are derived
//!   from [`direction_code`](super::mapping::direction_code) /
//!   [`state_code`](super::mapping::state_code) so the RDB name, the journal
//!   integer and the `Paused → RUNNING` decision have a single source of truth.
//! - **What each trial writes** — its state
//!   ([`exported_state`](super::mapping::exported_state)), objective values
//!   ([`exported_objective`](super::mapping::exported_objective)), params
//!   ([`exported_params`](super::mapping::exported_params)) and intermediate
//!   values ([`exported_intermediates`](super::mapping::exported_intermediates))
//!   come from the helpers the journal export calls.
//! - **Study and trial user attrs plus generated `atune:` attrs** — flattened by the *same*
//!   [`study_user_attrs`](super::study_user_attrs) /
//!   [`trial_user_attrs`](super::trial_user_attrs) the journal uses, their JSON
//!   values rendered by the same writer, into `study_user_attributes` /
//!   `trial_user_attributes` (`value_json` is `json.dumps(value)`, so a string
//!   attr is stored quoted). Each replicate's constraint vector stays in its
//!   fan payload; canonical constraints use `trial_system_attributes.constraints`.
//!
//! RDB-specific encodings:
//!
//! - **IDs are 1-based.** `studies.study_id = 1`; `trials.trial_id` counts from 1
//!   globally; `trials.number` is the 0-based per-study ordinal (they coincide for
//!   a single-study file but are kept distinct on purpose). `study_direction_id`,
//!   `param_id`, `trial_value_id`, `trial_intermediate_value_id` and
//!   `trial_user_attribute_id` are 1-based running counters, exactly as Optuna's
//!   ORM allocates them.
//! - **Datetimes** use Optuna's naive UTC RDB shape `YYYY-MM-DD HH:MM:SS.ffffff`:
//!   a **space** separator and six-digit micros; the journal uses `T` and
//!   `+00:00`. A
//!   `0`/absent millis is written `NULL` (an unfinished trial has a `NULL`
//!   `datetime_complete`).
//! - **Non-finite objective/intermediate values travel in a `value_type`
//!   column**, not the float column: `±inf` on both (see [`encoding::value_and_type`] /
//!   [`encoding::intermediate_value_and_type`]), and `NaN` **only** on intermediates,
//!   through Optuna's native `NAN` variant. A `NaN` *objective* has no Optuna
//!   representation and is handled as a lossy corner (below).
//!
//! # What is *not* written
//!
//! - **`study_system_attributes` is empty.** Trial system attributes carry only
//!   the canonical `constraints` list; foreign sampler state is not exported.
//! - **`trial_heartbeats` is empty** (its table still exists): heartbeats are a
//!   live-worker concern, meaningless in a point-in-time export.
//! - The per-seed **fan**, a failed trial's **error**, retry/worker/parent — all
//!   land in `trial_user_attributes` under `atune:` keys, exactly as the journal
//!   flattens them; nothing atune records is silently dropped.
//!
//! # Lossy corners (recorded, never silent)
//!
//! - **A `NaN` objective is exported as `FAIL`.** Optuna's `trial_values` table
//!   has no `NaN` variant and its loader asserts a `FINITE` value is non-`NULL`,
//!   so a `(NULL, 'FINITE')` row would make the *whole* study unloadable. A trial
//!   whose aggregate objective is `NaN` (a diverged fan) is therefore written
//!   with `state = 'FAIL'` and **no** `trial_values` row — exactly what Optuna's
//!   own `tell` does with a `NaN` objective — and the real state is preserved in
//!   the `atune:original_state` / `atune:objective_not_finite` user attrs (see
//!   [`super::mapping::nan_objective_degrade`]). A `NaN` **intermediate** is not lossy: it uses
//!   Optuna's native `NAN` variant and loads back as `nan`.
// Optuna interop uses converters only.

mod encoding;
mod export;
mod schema;
mod writer;

pub use export::{export_reader_rdb, export_study_rdb};
