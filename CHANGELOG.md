# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) — which
before 1.0 means that a **minor** bump may break any API.

<!-- --8<-- [start:body] -->

## \[Unreleased\]

Nothing has been published. No version of atune exists on crates.io or PyPI, so
there is no released line to compare against and no upgrade note to write. The
entries below describe what a first release would contain; the commit history is
the finer-grained record until then.

All crates in the workspace share one version and are released together, in the
order `atune_core` → `atune_derive` → `atune` → `atune_cli`.

### Added

- **The study model.** Studies, trials and the ask/tell loop, with budgets,
  bounded retries, typed failure records, and thread-parallel optimisation.
  Multi-objective studies with Pareto fronts, hypervolume and constraints.
- **Search spaces**, three ways into one engine: `#[derive(Space)]` on a
  configuration struct, a TOML `[space]` overlay for a program that already reads
  TOML, and define-by-run `suggest_*` calls inside the objective. Parameters are
  keyed by name and carry a typed value model.
- **Open search spaces**: a range declared `open` (any of the three spellings
  above, `suggest_open_f64`/`suggest_open_float` in code, or
  `around(c, times=n)` for a centre with no hard bounds) grows during the study
  when the best trials crowd its edge — bounded by an explicit limit, an
  expansion cap, a failure veto with rollback, and the zero line; every decision
  is a study event, every trial records the range it was actually drawn from,
  and samplers that cannot follow a moving bound are refused at `create`.
- **Samplers**: random, grid, quasi-random (Sobol), TPE, DEHB, NSGA-II, and —
  behind cargo features — CMA-ES, Gaussian-process expected improvement (in the
  log domain), and a cost-aware sampler. A rule-based picker chooses among them
  when asked to.
- **Schedulers** that pause, resume and fork rather than only prune: median,
  ASHA, Hyperband, Wilcoxon and a patience decorator, plus population-based
  training, PB2 and a freeze-thaw scheduler.
- **The multi-seed protocol**: several tune seeds per trial with paired common
  random numbers, per-seed results retained, a choice of aggregate including the
  interquartile mean, a disjoint test-seed set, and a final re-evaluation stage
  that reports the tune-versus-test gap.
- **An in-loop tuner** that adapts hyperparameters between updates of a single
  training run, cheap enough for a real-time loop.
- **Storage**: in-memory, an append-only journal (format version 5, with a
  documented compatibility rule and a committed golden), SQLite, and a storage
  server that remote workers share over TCP. A conformance suite that any
  out-of-tree backend can be held to.
- **Optuna interoperability**: journal import and export, and an RDB export, so
  an existing Optuna dashboard keeps working.
- **A command-line tool** (`atune`) with twelve subcommands, which tunes any
  program that reads its settings from its environment and prints a number.
- **A study doctor** (`atune doctor`, behind the `diagnose` feature as a
  library): findings that likely cost you budget — crowded bounds, scale
  mismatches, inert parameters, a stopped open-space side and which brake
  stopped it — each with evidence and a paste-ready fix.
- **A Python package** built with PyO3 and maturin, shipped as `abi3-py310`
  wheels with a type stub.
- **A study viewer** (`atune_gui`), native and in the browser, with per-seed band
  curves and a population-based-training lineage tree among its views.
- **Determinism as a tested contract**: identical results across thread counts,
  and identical results across the Rust and Python surfaces, compared as raw
  `f64` bits by a cross-language parity gate.
- **Hyperparameter importance** (PED-ANOVA), closed-form and deterministic.
- **A documentation site** whose reference pages are generated from the code and
  whose every code block is a real file that CI runs.

<!-- --8<-- [end:body] -->
