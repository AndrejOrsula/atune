# `atune`

**Rust-native hyperparameter optimization, built for reinforcement learning.**

This is the facade crate, and its re-export surface is the project's public
contract. It curates [`atune_core`](https://crates.io/crates/atune_core) into
the shape you should program against, and wires the optional,
heavier-dependency algorithms and storage backends behind feature flags. Depend
on this crate rather than on `atune_core` directly, so that feature unification
happens in exactly one place.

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

let best = study.best_trial()?.expect("256 trials were evaluated");
```

Storage is in memory by default — call `.storage(..)` for anything durable —
and the closure needs no type annotation, because `optimize` is bound by a
function trait. `optimize_with(&dyn Objective)` is the general form.

That listing is this crate's own `//!` quickstart, so `cargo test --workspace --doc` compiles and runs it; the repository `README.md` shows the same fifteen
lines, which is as close to one shared source as Markdown on crates.io and GitHub
allows.

The same study as a runnable file, with its output printed, is
`cargo run -p atune --example rastrigin`.

## What you get

- **Studies** — ask/tell, a thread-parallel `optimize` loop, budgets, bounded
  retries, and resume from durable storage.
- **Nine samplers** — `Random`, `Grid`, `Qmc` (Sobol), `Tpe`, `Dehb` and `Nsga2`
  always; `Cmaes`, `GpEi` (Gaussian process with the numerically-stable logEI
  acquisition) and `Carbs` (cost-aware) behind their features. `auto_sampler`
  picks one from the space, the budget and the directions when you would rather
  not.
- **Nine schedulers** that prune, pause, resume *and* fork — `MedianPruner`,
  `AshaPruner`, `HyperbandPruner`, `WilcoxonPruner`, the `Patient` decorator,
  `Pbt`, `FreezeThaw` and `NopScheduler`, plus `Pb2` behind its feature.
- **Four storage backends**, all passing the same conformance suite:
  `MemStorage`, the append-only `JournalStorage`, `SqliteStorage` (`sqlite`), and
  the network `RemoteStorage` + `atune serve` (`remote`).
- **Multi-objective studies** — `atune::pareto` (dominance, non-dominated
  sorting, crowding distance, feasibility-first typed constraints, exact
  2-D/3-D hypervolume) and `Study::pareto_front`, the answer `best_trial`
  correctly refuses to give when a study has more than one direction.
- **Search spaces three ways into one engine** — `#[derive(Space)]` on a config
  struct, the string DSL, and define-by-run `suggest_*` on `TrialCtx`. A range
  any of them declares `open` **grows while the study runs** when the best
  trials crowd its edge — bounded, vetoed on failure, journaled per decision,
  with every trial recording the range it actually saw — and
  `atune::diagnose` (the `diagnose` feature) is the advisory half: the same
  evidence as findings with a paste-ready fix, for bounds you would rather
  move yourself.
- **For reinforcement learning** — the multi-seed `SeedProtocol` (paired common
  random numbers, a choice of aggregate, a disjoint test-seed re-evaluation
  stage), PBT/PB2 fork lineages, and an in-loop `online` tuner.
- **Interoperability** — Optuna journal import and export plus RDB-SQLite export
  (`optuna-compat` / `optuna-rdb`), so an atune study opens in
  optuna-dashboard and an Optuna study imports into any atune backend; a Python
  package built from the `atune_py` crate; `transfer` to warm-start a study from
  a previous one; and PED-ANOVA hyperparameter importance (`importance`),
  deterministic and closed-form.
- **Runs that reproduce from a fixed seed** — trial-number-indexed for the
  stateless samplers on any number of threads, and single-worker-plus-replayable
  for the history-dependent ones (TPE, DEHB, CMA-ES, NSGA-II, GP-EI, CARBS).

Every sampler, scheduler and storage backend, with its feature and its own
one-line summary, is on the
[catalog](https://andrejorsula.github.io/atune/latest/reference/catalog/);
it is generated from this crate's re-export lists, so it cannot describe
something the facade does not export.

## Surface

| Path | Contents |
|---|---|
| `atune::prelude` | what writing an objective needs, and nothing else |
| crate root | the same names, for callers who dislike glob imports |
| `atune::{attrs, checkpoint, clock, error, exec, id, objective, online, pareto, sampler, scheduler, seed, seed_protocol, space, storage, study, telemetry, trial}` | one module per `atune_core` module, complete enough to *implement* a seam |
| `atune::{cmaes, gp, pb2, carbs, sqlite, remote, importance, optuna_compat, diagnose}` | the feature-gated algorithms and backends, one module each, present only with the feature named after it |
| `atune::{transfer, auto_sampler}` | warm-starting a study from a previous one, and the rule-based sampler picker |
| `atune::atune_core` | the escape hatch — everything, uncurated |

## Features

`default = ["system"]`, and there are thirteen in all. Every one of them — what it
turns on, what it pulls into your dependency graph, and whether it is on by
default — is on the
[feature reference](https://andrejorsula.github.io/atune/latest/reference/features/),
which is generated from the manifests and so cannot drift from them. Only
`async` is a reserved name with nothing behind it.

Without `system` the facade is `wasm32`-compatible, and `optimize` refuses a
`parallelism` above 1 rather than silently running sequentially.


**Pre-release.** No version has been published to crates.io and no API is
stable; a minor bump before 1.0 may break any of it. The guide, the API
reference and the changelog live in the
[atune repository](https://github.com/AndrejOrsula/atune).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
