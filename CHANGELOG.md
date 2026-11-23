# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) — which
before 1.0 means that a **minor** bump may break any API.

<!-- --8<-- [start:body] -->

## \[Unreleased\]

The first release; nothing has been published yet, so every item is new. The
[documentation](https://andrejorsula.github.io/atune/latest/) describes each in
full.

### Added

- **Python adoption**: optional `atune[optuna]` reading snapshots through
  `atune.optuna.to_optuna_study`, verified with Optuna 5.0.0's history,
  importance and Pareto plots; CPU Lightning, Stable-Baselines3 and
  CleanRL-style callback examples.
- **Optuna facade**: `import atune.optuna as optuna` runs Optuna 5 scripts on
  atune with one changed import. Optuna's study, trial, sampler, pruner,
  distribution, storage, logging and exception names map onto the native
  binding, including several open asks, `"auto"` Hyperband/ASHA resources,
  custom pruners and named in-memory studies. A study that needs something
  atune lacks (a custom sampler, an option with no atune equivalent, an
  Optuna database) runs on an installed Optuna with an
  `OptunaFallbackWarning`; `atune.optuna.set_fallback(False)` makes it an
  error. Optuna-only names such as `integration` are forwarded to Optuna, and
  plots delegate through a snapshot.
- **Studies**: ask/tell, budgets, bounded retries, typed failure records,
  thread-parallel optimization, multi-objective Pareto fronts with exact
  hypervolume, constraints, a cooperative stop handle, and a target value.
- **Search spaces**: `#[derive(Space)]`, the text DSL (`(name, spec)` pairs,
  for example from a TOML table the caller reads), and
  define-by-run `suggest_*` calls, including open ranges that grow within
  explicit limits.
- **Samplers**: Random, Grid, QMC (optionally scrambled), TPE, CMA-ES, GP-EI,
  NSGA-II, NSGA-III, DEHB, CARBS, and a cost-aware automatic choice, with
  Optuna 5 parity settings for TPE, CMA-ES, GP-EI, and QMC. The defaults are
  listed under Changed; the remaining settings (TPE's HSSP split, CMA-ES's
  active, separable, margin, and warm-start modes, GP-EI's ARD, constrained,
  pending-point, mixed-space, and multi-objective depth) are opt-in.
- **Schedulers**: Median, ASHA, Hyperband, Wilcoxon, Patient, PBT, PB2 (with
  opt-in model fixes), and Freeze-thaw; restarts, lineage, recipes,
  checkpoint evaluation, and a resource ledger for population training; the
  in-run `InRunPopulation` and IPBT controllers.
- **Reinforcement-learning protocol**: rung-synchronous multi-seed fans,
  held-out re-evaluation, and an in-loop online tuner.
- **Storage**: in-memory, a native journal, SQLite, and `atune serve` for
  remote workers, with Optuna 5.0.0 journal import and export and RDB export.
- **Tools**: the `atune` CLI (`run`, `ask`/`tell`, `top`, `report`, `doctor`,
  `importance`, `recipe`, `serve`, and more), PED-ANOVA importance, a study
  viewer, a live browser demo, and a spacedeck executor.
- **Python**: the `atune` package with Optuna-style verbs, typed stubs, the
  population controllers, and `AtuneError` subclasses that keep a retryable
  error (`RetryableError`) apart from an uncertain commit
  (`OutcomeUncertainError`).
- **Determinism**: seeded, bit-reproducible decisions, asserted between Rust
  and Python by the parity gate.

### Changed

- **Poisoned locks are terminal:** a panic while a lock is held no
  longer lets later calls read the state that lock protected. On a journal
  handle whose writer queue is poisoned, writes return `Error::Storage`; a
  write the queue had already admitted, whose outcome is unknown, returns
  `Error::OutcomeUncertain`. A trial's lease renewal treats poisoned
  bookkeeping as a lost lease, and stopping its guard becomes best-effort, so
  the backend's token fence decides ownership. `atune_gui`'s derived-view
  cache, once poisoned, rebuilds each view instead of reading cached entries.
- **Style-guide surface:** `atune::output::StagedOutput` is
  `#[must_use]`, so dropping the guard without committing it warns. The
  `atune_gui` chart extension trait is renamed from `EguiCharts` to
  `EguiChartsExt`; import the new name.
- **Style-guide pass 4:** `WilcoxonReport::one_sided_p` takes the
  study's `Direction` instead of a `positive_is_worse` flag: pass
  `Direction::Minimize` where you passed `true` and `Direction::Maximize`
  where you passed `false`.
- **Style-guide follow-ups:** `atune::scheduler::RestartMode`,
  `atune::pb2::Explore` and `atune_core::exec::CappedRun` are
  `#[non_exhaustive]`, so a `match` on one outside its crate needs a wildcard
  arm. `atune::storage::FailedOver` is `#[non_exhaustive]`: read its fields;
  only `atune_core` builds it.
- **Style-guide iterator parameters:** `wilcoxon_signed_rank` and
  `wilcoxon_worse` take `impl IntoIterator<Item: Borrow<f64>>` instead of
  `&[f64]`. Slices, arrays, `&Vec<f64>` and iterators all pass; an empty
  literal needs its element type, and the functions no longer coerce to a
  `fn(&[f64])` pointer.
- **Rust API borrow and named-field pass:** `Storage::get_state`
  takes `&Scope`; pass a reference. `Storage::write_params` takes
  `&[ParamWrite]` instead of `(name, distribution, value)` triples; build each
  entry as a `ParamWrite` struct literal. `Storage::sync` returns a `SyncPage`
  instead of a `(deltas, cursor)` pair; read `page.deltas` and `page.cursor`
  (`more` is always `false` for this unbounded read), and implementors build
  the page. `FrozenTrial::intermediates` holds `Intermediate { step, values }`
  and `last_intermediate` returns `Option<&Intermediate>`; replace tuple
  construction and `.0`/`.1` access with the named fields. Its serde form is
  still the `(step, values)` tuple, so journal, SQLite and wire bytes do not
  change. `ImportTrial::intermediates` and `ReplicateResult::intermediates`
  hold `Intermediate` too, and their import-batch and state-blob serde is
  still the tuple. `FinalizationObservation::new` takes a `FinalizationHold` (`Held` or
  `Vacant`) instead of `held: bool`; `held()` still returns a `bool`, and the
  serialized field is still a bool. `Gp::posterior`, `TvGp::posterior`, and
  `TvGp::posterior_standardized` return `Posterior { mean, variance }`
  instead of a `(mean, variance)` pair. `Ipbt::report` and
  `InRunPopulation::report` take a `Feasibility` (`Feasible` or `Infeasible`;
  `Feasibility::from_feasible` converts a bool) instead of `feasible: bool`;
  Python keeps its `feasible=` keyword. The importance functions and
  `importance::normalized` use `ParamImportance { name, importance }` instead
  of `(name, importance)` pairs; Python still returns a dict and the CLI's
  output is unchanged. `TrialCheckpoints::latest` and `latest_for` return
  `Option<CheckpointRef<'_>>` with `step` and `reference` fields instead of a
  `(step, reference)` pair.
- **Rust API migration:** fallible constructors use
  `try_new` names. `ParamWrite` now has named `name`, `distribution`, and
  `value` fields; migrate tuple construction to a struct literal. Its serde
  representation remains the same three-element tuple, and
  `Storage::write_params` takes `&[ParamWrite]`. The options
  constructors now take `Scale` in place of `log: bool`; `Distribution` still
  serializes its `log: bool` field. `FencedMutation` is non-exhaustive, and future operations
  must yield `Error::Unsupported` before mutation or send; fallible external
  conversion uses `TryFrom`. Existing mutation wire variants are unchanged.
  The version 1 fixture remains as a historical compatibility fixture.
  No old-name compatibility shims are provided. The next
  compatible minor release containing this break must be `0.2.0`; this entry
  is Unreleased and does not bump workspace crate versions. Infallible static
  factories also use `new` or descriptive `new_with_*` names, including
  `Budget::new_with_trials` and `Qmc::new_with_halton`.
- The native journal moved to format v6, then v7 (next entry): an append writes one immutable
  extent to the writer's own data file under `<journal>.d/` plus a bounded
  head, instead of rewriting the whole file, so append cost no longer grows
  with history. A writable open migrates a v1–v5 journal once; stop every
  older handle first. Read-only opens of older journals do not migrate.
- The native journal compacts online at format v7: when the next
  record would pass `max_records` or `max_journal_bytes`, a writer replaces
  the published history with one `base` record of its replayed state and
  deletes the superseded data files, so the lease renewals of long-running
  trials no longer exhaust those caps. `JournalStorage::compact` compacts on
  demand; `JournalOptions::compaction(false)` turns the automatic one off.
  New journals are v7, a v6 journal stays v6 until its first compaction, and
  a build that predates v7 refuses a v7 journal. A state that would not load
  under the writer's own caps does not compact, and the write fails with the
  cap's `ResourceLimit`.
- The journal caps are options of every opener: `--journal-max-records`
  and `--journal-max-bytes` on each `atune` subcommand that opens a study,
  `journal_max_records=` and `journal_max_bytes=` on `atune.create_study` and
  `atune.load_study`, and `atune::open_storage_with_options` and
  `open_storage_read_only_with_options` in Rust. A journal does not record its
  caps, so every opener of a journal grown past the defaults passes the same
  values; a cap given for a spec other than a `*.atj` journal is refused.
- A pruned trial keeps an imported objective vector. Optuna imports
  of multi-objective pruned trials keep their values, which Optuna export
  and the Pareto and objective views read. The journal writes such a
  terminal only as a v8 record, raising the header from v7 in the same
  fenced rename; v8 readers keep reading v7, and a build that predates v8
  refuses a v8 journal. SQLite schema v8 adds a migration rung from v7 with
  no table change. The remote protocol negotiates atomic-import V2 within
  wire v5 and refuses value-bearing pruned imports to V1-only peers.
- A paged remote `sync` reads at a sequence-bound epoch. `atune serve`
  pins the study head with the new provided `Storage::sync_head`, then reads
  the backend one bounded `sync_limited` page at a time instead of
  materializing the feed. A trial changed after the first page arrives in the
  next `sync`. Wire v5 is unchanged; a third-party backend should override
  `sync_head`, whose default reads the whole feed.
- Sampler defaults: `Tpe::new()` is multivariate, with discrete
  kernels, log-space scoring, the linear good-set split, Optuna's bandwidths,
  and sharpening on (it stands aside once an open range grows);
  `Qmc::new()` and `Qmc::new_with_halton()` assign dimensions in definition
  order; `GpEi::new()` uses Optuna's startup and acquisition search;
  `Cmaes::new()` uses Optuna initialization and saves snapshot v2. Seeded
  output of these constructors, of `auto` and the CLI that build on them, and
  of the matching Python keyword defaults (now `True`) changes. Each earlier
  default stays reachable bit for bit through the setting's `with_*(false)`
  builder or `False` keyword. A CMA-ES v1 state blob restored into the default
  sampler is a typed `Error::Sampler` that names
  `Cmaes::new().with_optuna_init(false)`. `atune-solver` gains `--opt-out`.
- Univariate TPE (now `Tpe::new().with_multivariate(false)`) reads a
  one-parameter marginal from compact per-subtree rows that `StudyView` clones
  share, and splits without cloning observations: per ask at 10⁵ trials is
  10.2× that at 10⁴, down from 16.7×, with seeded output unchanged bit for bit.
- `Pb2` fits its model to at most the newest 512 improvement rows by report
  step, the window GP-EI and CARBS use, so a decision's model fit no
  longer grows with the study; collecting the rows still reads every trial.
  The default lineage path kept every row and
  `with_segments` kept 256; seeded output changes only for a study past those
  counts.
<!-- --8<-- [end:body] -->
