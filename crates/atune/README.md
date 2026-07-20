# `atune`

**Rust-native hyperparameter optimization, built for reinforcement learning.**

This is the facade crate, and its re-export surface is the project's public
contract. It curates [`atune_core`](https://crates.io/crates/atune_core) into
the shape you should program against, and wires the optional,
heavier-dependency algorithms and storage backends behind feature flags. Depend
on this crate rather than on `atune_core` directly, so that feature unification
happens in exactly one place.

## Implemented so far

The facade exports the capabilities implemented so far:

- `Study`, with ask/tell and a thread-parallel `optimize` loop;
- the `Random` and `Grid` samplers, and `MemStorage`;
- the define-by-run `suggest_*` API on `TrialCtx`;
- runs that reproduce exactly from a fixed seed, on any number of threads.

Not implemented yet: TPE, journal storage, `#[derive(Space)]` and the CLI's subcommands.
The public API may still evolve.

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
| `atune::{clock, error, id, objective, sampler, scheduler, seed, space, storage, study, trial}` | one module per `atune_core` module, complete enough to *implement* a seam |
| `atune::atune_core` | the escape hatch — everything, uncurated |

## Features

| Feature | Default | Meaning |
|---|---|---|
| `system` | yes | OS facilities: system clock, thread-parallel `optimize` |
| `conformance` | no | Re-exports the storage conformance suite as `atune::storage::conformance` |

Without `system` the facade is `wasm32`-compatible, and `optimize` refuses a
`parallelism` above 1 rather than silently running sequentially.



## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
