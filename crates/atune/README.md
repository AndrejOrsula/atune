# `atune`

**Rust-native hyperparameter optimization, built for reinforcement learning.**

This is the facade crate: it re-exports
[`atune_core`](https://crates.io/crates/atune_core) and wires the optional,
heavier-dependency algorithms and storage backends behind feature flags. Depend
on this crate rather than on `atune_core` directly.

## Features

| Feature | Default | Meaning |
|---|---|---|
| `system` | yes | OS facilities: system clock, thread-parallel `optimize` |
| `conformance` | no | Storage conformance suite |


Implemented so far.
## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
