# atune

**Rust-native hyperparameter optimization, built for reinforcement learning.**

## Quickstart

Tune the 2-D Rastrigin function on four threads, reproducibly — three API
statements, no storage, sampler, clock or `Arc` in sight:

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

`cargo run -p atune --example rastrigin` prints byte-identical output on every
run: with a stateless sampler, the parameters of trial *n* are a pure function
of the study seed and *n*, so the thread count changes the wall clock and
nothing else.

## Repository layout

| Path | Contents |
|---|---|
| `crates/atune_core` | Model, traits, samplers, schedulers, storage — `wasm32`-clean |
| `crates/atune` | Facade: re-exports, feature wiring, heavy-dependency algorithms |
| `crates/atune_cli` | The `atune` binary — `run`/`ask`/`tell`/`best`/`trials` |
| `crates/atune_derive` | `#[derive(Space)]` — a typed config struct as a search space |

## License

Licensed under either of [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at
your option.
