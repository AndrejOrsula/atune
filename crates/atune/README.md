# `atune`

**Rust-native hyperparameter optimization, built for reinforcement learning.**

This is the facade crate, and its re-export surface is the project's public
contract. It curates [`atune_core`](https://crates.io/crates/atune_core) into
the shape you should program against, and wires the optional,
heavier-dependency algorithms and storage backends behind feature flags. Depend
on this crate rather than on `atune_core` directly, so that feature unification
happens in exactly one place.

## Implemented so far

Implemented so far. What exists is what is exported:

- `Study`, with ask/tell and a thread-parallel `optimize` loop;
- the `Random`, `Grid`, `Qmc` (Sobol), `Tpe`, `Dehb` and `Nsga2` samplers, plus
  **`Cmaes`** behind the `cmaes` feature;
- the `MedianPruner`, `AshaPruner`, `HyperbandPruner`, `Patient`,
  `WilcoxonPruner` and `Pbt` schedulers;
- **multi-objective** studies: `atune::pareto` (dominance, non-dominated
  sorting, crowding distance, feasibility-first typed constraints, exact
  2-D/3-D hypervolume) and `Study::pareto_front` — the answer `best_trial`
  correctly refuses to give when a study has more than one direction;
- `MemStorage` and `JournalStorage`, plus **`SqliteStorage`** (`sqlite`) and the
  network **`RemoteStorage`** + `atune serve` (`remote`); the multi-seed
  `SeedProtocol`, the string DSL and `#[derive(Space)]`;
- the define-by-run `suggest_*` API on `TrialCtx`;
- **Optuna interoperability** (`optuna-compat` / `optuna-rdb`): import an Optuna
  journal, export to an Optuna journal or RDB-sqlite that optuna-dashboard reads;
- **PED-ANOVA hyperparameter importance** (`importance`), deterministic and
  closed-form;
- a **Python package** (`atune` on PyPI, built from the `atune_py` crate) with an
  Optuna-familiar API — the multi-seed fan and PBT lineage work through it;
- runs that reproduce exactly from a fixed seed — trial-number-indexed for the
  stateless samplers on any number of threads, and single-worker-plus-replayable
  for the history-dependent ones (TPE, DEHB, CMA-ES, NSGA-II).

The egui/wasm GUI and frontier samplers are not implemented yet.
No API is stable yet.

## Quickstart

```rust
use atune::prelude::*;

let study = Study::builder()
    .parallelism(4)
    .budget(Budget::trials(256))
    .create(StudyConfig::new("rastrigin").with_seed(42))?;

study.optimize(|ctx| {
    let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
    let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
    let bowl = |v: f64| v.mul_add(v, -10.0 * (std::f64::consts::TAU * v).cos());
    Ok((20.0 + bowl(x) + bowl(y)).into())
})?;

let best = study.best_trial()?;
```

Storage is in memory by default — call `.storage(..)` for anything durable —
and the closure needs no type annotation, because `optimize` is bound by a
function trait. `optimize_with(&dyn Objective)` is the general form.

The same program is runnable as
`cargo run -p atune --example rastrigin`.

## Surface

| Path | Contents |
|---|---|
| `atune::prelude` | what writing an objective needs, and nothing else |
| crate root | the same names, for callers who dislike glob imports |
| `atune::{clock, error, id, objective, pareto, sampler, scheduler, seed, space, storage, study, trial}` | one module per `atune_core` module, complete enough to *implement* a seam |
| `atune::cmaes` | the in-house CMA-ES sampler and its constants (`cmaes` feature) |
| `atune::sqlite` | the `SqliteStorage` backend, its options and its schema version (`sqlite` feature) |
| `atune::storage::RemoteStorage`, `atune::remote` | the network storage backend and `serve` loop (`remote` feature) |
| `atune::importance` | PED-ANOVA hyperparameter importance (`importance` feature) |
| `atune::optuna_compat` | Optuna journal/RDB import & export (`optuna-compat` / `optuna-rdb` features) |
| `atune::atune_core` | the escape hatch — everything, uncurated |

## Features

| Feature | Default | Meaning |
|---|---|---|
| `system` | yes | OS facilities: system clock, thread-parallel `optimize` |
| `conformance` | no | Re-exports the storage conformance suite as `atune::storage::conformance` |
| `cmaes` | no | **`atune::cmaes::Cmaes`** — the in-house CMA-ES sampler. Pulls [`faer`](https://crates.io/crates/faer) (pure Rust, no BLAS, no GPU) for the one thing it needs a decomposition for: the symmetric eigendecomposition of the covariance. Gated so `atune_core` never gains a `faer` edge in any feature combination and stays `wasm32`-clean by construction |
| `sqlite` | no | **`atune::storage::SqliteStorage`** — a study in one SQLite database. Pulls [`rusqlite`](https://crates.io/crates/rusqlite) with `bundled`, so a build needs a C compiler but **no system libsqlite3**. Implies `system`. WAL mode, `BEGIN IMMEDIATE` transactions and a busy timeout make many workers on one host safe; the schema is versioned, migrated forward and refuses a newer one; floats live in `REAL` columns and round-trip bit for bit. The `SELECT`-it-yourself counterpart to the shared-filesystem journal |
| `importance` | no | **`atune::importance`** — in-house **PED-ANOVA** hyperparameter importance: closed-form, deterministic, per-objective; matches Optuna's `PedAnovaImportanceEvaluator`. Powers `atune importance` and the report's importance table |
| `optuna-compat` | no | Optuna interoperability: journal **export** (`atune export --optuna`) **and import** (`atune import`) — an atune study opens in optuna-dashboard, and an Optuna journal imports into any atune backend |
| `optuna-rdb` | no | Optuna **RDB-sqlite export** (`atune export --optuna-rdb`): writes Optuna's own sqlite schema so `optuna.load_study(storage="sqlite:///…")` reads it. Implies `optuna-compat` + `sqlite` |
| `remote` | no | **`atune::storage::RemoteStorage`** + `atune serve`: a network `Storage` backend over TCP (newline-delimited JSON, loopback default), so workers on several machines share one study. Passes the storage conformance suite over the wire unchanged. std-net only, no new dependency |

Without `system` the facade is `wasm32`-compatible, and `optimize` refuses a
`parallelism` above 1 rather than silently running sequentially.



## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
