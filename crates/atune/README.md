# `atune`

**Rust-native hyperparameter optimization for reinforcement learning.**

This facade curates [`atune_core`](https://crates.io/crates/atune_core) and
owns feature wiring for optional algorithms and storage backends. Depend on
`atune` for the public API; its re-exports are the project's supported Rust
surface.

## Quickstart

```rust
use atune::space::Scale;
use atune::study::{Budget, Study, StudyConfig};

let study = Study::builder()
    .parallelism(4)
    .budget(Budget::new_with_trials(256))
    .create(StudyConfig::new("rastrigin").with_seed(42))?;

study.optimize(|ctx| {
    let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
    let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
    let bowl = |v: f64| v.mul_add(v, -10.0 * (std::f64::consts::TAU * v).cos());
    Ok((20.0 + bowl(x) + bowl(y)).into())
})?;

let best = study.best_trial()?.expect("256 trials were evaluated");
```

Storage is in memory by default; call `.storage(..)` for durable studies.
`optimize_with(&dyn Objective)` accepts the general objective trait.

The same study as a runnable file, with its output printed, is
`cargo run -p atune --example rastrigin`.

## What you get

- **Studies:** ask/tell, parallel `optimize`, budgets, retries, and durable
  resume. Memory storage is the default.
- **Algorithms:** ten samplers, nine schedulers, four storage backends, and
  multi-objective studies. The catalog lists each algorithm and its feature.
- **Search spaces:** `#[derive(Space)]`, a string DSL, or define-by-run
  `suggest_*`; declared open bounds can grow during a study. `diagnose` reports
  actionable findings without changing a study.
- **Reinforcement learning:** multi-seed evaluation, PBT/PB2 lineages,
  checkpoint and recipe evaluation, resource ledgers, and online tuning. See
  the [population training guide](https://andrejorsula.github.io/atune/latest/howto/population-based-training/).
- **Interoperability:** Optuna journal import/export, RDB-SQLite export,
  warm-start transfer, PED-ANOVA importance, and Python bindings.
- **Reproducibility:** fixed seeds produce repeatable trajectories, including
  replayable histories for stateful samplers.

Every sampler, scheduler and storage backend, with its feature and its own
one-line summary, is on the
[catalog](https://andrejorsula.github.io/atune/latest/reference/catalog/);
it is generated from this crate's re-export lists, so it cannot describe
something the facade does not export.

## Surface

| Path | Contents |
|---|---|
| `atune::{attrs, checkpoint, clock, error, exec, id, objective, online, pareto, sampler, scheduler, seed, seed_protocol, space, storage, study, telemetry, trial}` | Core APIs and extension seams |
| `atune::{cmaes, gp, pb2, carbs, sqlite, remote, importance, optuna_compat, diagnose}` | Optional algorithms and backends, gated by matching features |
| `atune::{transfer, auto_sampler, output}` | Warm starts, sampler selection, and staged file publication (`system`) |
| `atune::atune_core` | Uncurated core escape hatch |

## Features

`system` is the default. The complete feature list and dependency effects are
in the generated
[feature reference](https://andrejorsula.github.io/atune/latest/reference/features/).
Only `async` is a reserved name with nothing behind it.

Without `system` the facade is `wasm32`-compatible, and `optimize` refuses a
`parallelism` above 1 rather than silently running sequentially.

## Compatibility

Pre-release; APIs may change before 1.0. See the
[versioning and stability guide](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/).

## License

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
