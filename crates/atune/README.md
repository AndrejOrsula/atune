# `atune`

**Hyperparameter optimization for reinforcement learning, written in Rust.**

Rust API built on [`atune_core`](https://crates.io/crates/atune_core), with
optional algorithms and storage backends.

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

Storage defaults to memory; use `.storage(..)` for durable studies. Run the
example with `cargo run -p atune --example rastrigin`.

## What you get

- **Studies:** ask/tell, parallel `optimize`, budgets, retries, and resume.
- **Algorithms:** samplers, schedulers, storage backends, and multi-objective
  studies. See the generated
  [catalog](https://andrejorsula.github.io/atune/latest/reference/catalog/).
- **Search spaces:** `#[derive(Space)]`, the string DSL, or define-by-run
  `suggest_*`; open bounds can grow during a study. `diagnose` is read-only.
- **Reinforcement learning:** multi-seed evaluation, PBT/PB2 lineages,
  checkpoint and recipe evaluation, resource ledgers, and online tuning. See
  the [population training guide](https://andrejorsula.github.io/atune/latest/howto/population-based-training/).
- **Interoperability:** Optuna journal import/export, RDB-SQLite export,
  warm starts, PED-ANOVA importance, and Python bindings.
- **Reproducibility:** fixed seeds and deterministic objectives repeat on one
  worker; parallel stateful runs can be replayed from history.

<a id="surface"></a>

## Module paths

| Path | Contents |
|---|---|
| `atune::{attrs, checkpoint, clock, error, exec, id, objective, online, pareto, sampler, scheduler, seed, seed_protocol, space, storage, study, telemetry, trial}` | Core APIs and extension points |
| `atune::{cmaes, gp, pb2, carbs, sqlite, remote, importance, optuna_compat, diagnose}` | Optional algorithms and backends, enabled by matching features |
| `atune::{transfer, auto_sampler, output}` | Warm starts, sampler selection, and staged file publication (`system`) |
| `atune::atune_core` | Direct access to the core crate |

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
