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

- **Studies**: ask/tell, budgets, bounded retries, typed failure records,
  thread-parallel optimization, multi-objective Pareto fronts with exact
  hypervolume, constraints, a cooperative stop handle, and a target value.
- **Search spaces**: `#[derive(Space)]`, a TOML `[space]` overlay, and
  define-by-run `suggest_*` calls, including open ranges that grow within
  explicit limits.
- **Samplers**: Random, Grid, QMC (optionally scrambled), TPE, CMA-ES, GP-EI,
  NSGA-II, NSGA-III, DEHB, CARBS, and a cost-aware automatic choice. Optuna 5
  parity settings (multivariate and multi-objective TPE, CMA-ES modes, GP-EI
  depth) are opt-in and leave default output unchanged.
- **Schedulers**: Median, ASHA, Hyperband, Wilcoxon, Patient, PBT, PB2 (with
  opt-in model fixes), and Freeze-thaw; restarts, lineage, recipes,
  checkpoint evaluation, and a resource ledger for population training; the
  in-run `InRunPopulation` and IPBT controllers.
- **Reinforcement-learning protocol**: rung-synchronous multi-seed fans,
  held-out re-evaluation, and an in-loop online tuner.
- **Storage**: in-memory, a native journal, SQLite, and `atune serve` for
  remote workers, with Optuna 5.0.0 journal and RDB import and export.
- **Tools**: the `atune` CLI (`run`, `ask`/`tell`, `top`, `report`, `doctor`,
  `importance`, `recipe`, `serve`, and more), PED-ANOVA importance, a study
  viewer, a live browser demo, and a spacedeck executor.
- **Python**: the `atune` package with Optuna-style verbs, typed stubs, and the
  population controllers.
- **Determinism**: seeded, bit-reproducible decisions, asserted between Rust
  and Python by the parity gate.

<!-- --8<-- [end:body] -->
