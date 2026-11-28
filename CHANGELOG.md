# Changelog

This changelog follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a
minor bump may break any API.

<!-- --8<-- [start:body] -->

## [0.2.0] - 2026-11-28

The first public release. See the
[documentation](https://andrejorsula.github.io/atune/latest/).

### Added

- Python integration adds optional `atune[optuna]` support and Optuna study
  snapshots through `atune.optuna.to_optuna_study`. It also adds journal
  import/export, RDB export, and CPU training examples for Lightning,
  Stable-Baselines3 and CleanRL-style callbacks. Snapshot plots and history,
  importance and Pareto views were checked with Optuna 5.0.0.
- The Optuna facade lets `import atune.optuna as optuna` run Optuna 5 scripts
  with one import change. Study, trial, sampler, pruner, distribution,
  storage, logging and exception names. These names map to atune, including
  multiple open asks, "auto" Hyperband/ASHA resources, custom pruners and
  named in-memory studies. Unsupported options, custom samplers and Optuna
  databases use installed Optuna with `OptunaFallbackWarning`. Call
  `atune.optuna.set_fallback(False)` to raise an error instead. Optuna-only
  names such as integration are forwarded, and plots use a snapshot.
- Studies support ask/tell, budgets, bounded retries, typed failure records,
  thread-parallel optimization, multi-objective Pareto fronts with exact
  hypervolume, constraints, cooperative stopping and target values. Define
  spaces with `#[derive(Space)]`, the `(name, spec)` text DSL, or define-by-run
  `suggest_*` calls, including bounded open ranges.
- Available samplers include Random, Grid, optionally scrambled QMC, TPE,
  CMA-ES, GP-EI, NSGA-II, NSGA-III, DEHB, CARBS and cost-aware automatic
  selection. Optuna 5 parity settings are available for TPE, CMA-ES, GP-EI and
  QMC. Other options remain opt-in as listed under Changed.
- Available schedulers include Median, ASHA, Hyperband, Wilcoxon, Patient,
  PBT, PB2 (with opt-in model fixes) and Freeze-thaw. Training features include
  restarts, lineage, recipes, checkpoint evaluation, resource tracking,
  InRunPopulation, IPBT, multi-seed evaluation and an online tuner.
- Storage includes in-memory, native journal and SQLite backends, plus remote
  workers through `atune serve`. Tools include the atune CLI, PED-ANOVA
  importance, study viewer, browser demo and external job executors.
- The Python package includes Optuna-style verbs, typed stubs, population
  controllers and `AtuneError` subclasses. `RetryableError` means the error
  can be retried. `OutcomeUncertainError` means the commit outcome is unknown.
- Seeded decisions are bit-reproducible and checked between Rust and Python.
- Each GitHub release carries prebuilt `atune` binaries for Linux and macOS
  on x86_64 and aarch64, and for Windows on x86_64; the Linux builds are
  static. `install.sh` (Linux and macOS) and `install.ps1` (Windows) pick the
  archive for the machine, check its SHA-256 digest and install the binary
  into `~/.local/bin`.

### Changed

- Poisoned locks are terminal. Calls no longer read state protected by
  a lock after a panic. A write through a journal handle with a poisoned writer
  queue returns `Error::Storage`. If the queue already admitted a write and its
  outcome is unknown, it returns `Error::OutcomeUncertain`.
  Poisoned lease-renewal bookkeeping means the lease is lost. Guard shutdown is
  best-effort. The backend rejects stale owner tokens. If the `atune_gui` view
  cache is poisoned, each view is rebuilt.
- Staged output and chart extension. Dropping
  `atune::output::StagedOutput` without committing it warns because it is
  `#[must_use]`. Rename the `atune_gui` chart trait import from `EguiCharts` to
  `EguiChartsExt`.
- Wilcoxon direction argument. `WilcoxonReport::one_sided_p` replaces
  the `positive_is_worse` bool with `Direction`. Where you passed `true`, pass
  `Direction::Minimize`. Where you passed `false`, pass `Direction::Maximize`.
- Non-exhaustive types. These types use `#[non_exhaustive]`:
  `atune::scheduler::RestartMode`,
  `atune::pb2::Explore`, `atune_core::exec::CappedRun` and
  `atune::storage::FailedOver`. Add a wildcard arm when matching on them
  outside their defining crate. Only `atune_core` constructs `FailedOver`.
  Read its fields.
- Iterator parameters. `wilcoxon_signed_rank` and `wilcoxon_worse` now
  take impl `IntoIterator<Item: Borrow<f64>>` instead of `&[f64]`. Slices,
  arrays, `&Vec<f64>` and iterators work. Specify the type of an empty literal.
  These functions no longer coerce to `fn(&[f64])`.
- Named Rust API fields and return types. `Storage::get_state` takes
  `&Scope`. `Storage::write_params` takes `&[ParamWrite]` with named `name`,
  `distribution` and `value` fields. `Storage::sync` returns `SyncPage`.
  Read `page.deltas` and `page.cursor`. For this unbounded read, `more` is
  always `false`. Storage implementors must return the `SyncPage`.
  `FrozenTrial::intermediates`, `ImportTrial::intermediates` and
  `ReplicateResult::intermediates` use `Intermediate { step, values }`.
  `last_intermediate` returns `Option<&Intermediate>`.
  `FinalizationObservation::new` takes `FinalizationHold::{Held, Vacant}`.
  `held()` and its serialized field remain bool. `Gp::posterior`,
  `TvGp::posterior` and `TvGp::posterior_standardized` return
  `Posterior { mean, variance }`. `Ipbt::report` and
  `InRunPopulation::report` take `Feasibility::{Feasible, Infeasible}`.
  Use `Feasibility::from_feasible` to convert a bool. Python keeps
  `feasible=`. Importance functions and `importance::normalized` return
  `ParamImportance { name, importance }`. Python still returns a dict, and
  CLI output is unchanged. `TrialCheckpoints::latest` and `latest_for` return
  `Option<CheckpointRef<'_>>` with `step` and `reference` fields.
  Existing tuple serialization remains unchanged in journals, SQLite, wire
  data, import batches and state blobs.
- Rust API migration. Fallible constructors use `try_new` or
  `try_new_with_*` names. Infallible factories use `new` or descriptive
  `new_with_*` names, including `Budget::new_with_trials` and
  `Qmc::new_with_halton`. `ParamWrite` uses named fields and still serializes
  as the same three-element tuple.
  Options constructors take `Scale` instead of `log: bool`.
  `Distribution` still serializes its `log: bool` field. `FencedMutation` is
  non-exhaustive. Future operations must return `Error::Unsupported` before
  mutation or send. Use `TryFrom` for fallible external conversion. Existing
  mutation wire variants do not change. No old-name compatibility shims are
  provided. The compatible minor release with this break is 0.2.0 for both Rust
  and Python.
- Native journal format v6 writes each append to a new data file under
  `<journal>.d/` and updates a bounded head instead of rewriting the whole
  journal, so append cost no longer grows with history. A writable open
  migrates v1–v5 once. Stop all handles from older builds before opening it
  for migration. Read-only opens do not migrate older journals.
- Native journal format v7 compacts online. If the next record would
  exceed `max_records` or `max_journal_bytes`, the writer replaces history with one
  `base` record and removes superseded data files. `JournalStorage::compact`
  compacts on demand. `JournalOptions::compaction(false)` disables automatic
  compaction. New journals are v7. A v6 journal stays v6 until first
  compaction. Builds predating v7 refuse v7 journals. If the current state
  cannot reopen under the writer's caps, compaction is skipped and the write
  fails with `ResourceLimit`.
- Journal caps apply to every opener. Pass `--journal-max-records` and
  `--journal-max-bytes` to each atune subcommand that opens a study. Set
  `journal_max_records=` and `journal_max_bytes=` on `atune.create_study` and
  `atune.load_study`. Rust callers pass them to
  `atune::open_storage_with_options` or `open_storage_read_only_with_options`.
  Journals do not store their caps. Every opener must pass the same values
  when a journal exceeds the defaults. Caps are refused for non-`*.atj` specs.
- Pruned trials retain imported objective vectors, including values
  from multi-objective Optuna imports. Optuna export and Pareto/objective views
  read those values. The journal writes a value-bearing pruned terminal as a
  v8 record and atomically raises the header from v7. V8 readers still read v7.
  Older builds refuse v8. SQLite schema v8 adds a v7 migration rung without
  table changes. Wire v5 negotiates `atomic-import V2`. It refuses
  value-bearing pruned imports with V1-only peers.
- Remote paged sync reads use a consistent study-head snapshot.
  `atune serve` captures the head with `Storage::sync_head` and fetches bounded
  `sync_limited` pages. Changes after page one appear in the next sync.
  Wire v5 is unchanged. Third-party backends should override `sync_head`.
  Its default reads the full feed.
- Sampler defaults. `Tpe::new()` enables multivariate sampling,
  discrete kernels, log-space scoring, linear good-set split, Optuna
  bandwidths and sharpening. Sharpening stands aside after an open range grows.
  `Qmc::new()` and `Qmc::new_with_halton()` assign dimensions in definition
  order. `GpEi::new()` uses Optuna startup and acquisition search.
  `Cmaes::new()` uses Optuna initialization and snapshot v2. These defaults
  change seeded results for the constructors, `auto`, the CLI and matching
  Python keyword defaults, now `True`. Previous defaults remain available
  bit for bit through `with_*(false)` or `False`. Restoring a CMA-ES v1 state
  blob into the default sampler returns `Error::Sampler` naming
  `Cmaes::new().with_optuna_init(false)`. `atune-solver` adds `--opt-out`.
  TPE's HSSP split, CMA-ES active, separable,
  margin and warm-start modes, and GP-EI ARD, constrained, pending-point,
  mixed-space and multi-objective depth remain opt-in.
- Select univariate TPE with `Tpe::new().with_multivariate(false)`. It reads
  compact shared rows and splits without cloning observations. Seeded results
  remain unchanged bit for bit.
- `Pb2` fits its model to at most the newest 512 improvement rows by report
  step. Collecting the rows still reads every trial. The default lineage
  path keeps every row, while `with_segments` keeps 256. Seeded results change
  only for studies beyond those counts.

<!-- --8<-- [end:body] -->
