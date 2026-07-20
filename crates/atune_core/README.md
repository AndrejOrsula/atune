# `atune_core`

The mandatory, dependency-light core of [`atune`](https://github.com/AndrejOrsula/atune):
the domain model (studies, trials, search spaces), the four plugin seams
(`Storage`, `Sampler`, `Scheduler`, `Objective`), the in-memory storage backend
and the built-in stateless samplers.

This crate stays `wasm32-unknown-unknown`-green: everything that needs an
operating system (the system clock, thread-parallel `optimize`, and later
filesystem-backed storage) sits behind the `system` feature, which is on by
default and off under `--no-default-features`.

Most users should depend on the [`atune`](https://crates.io/crates/atune)
facade instead of this crate directly.

## Features

| Feature | Default | Meaning |
|---|---|---|
| `system` | yes | OS facilities: system clock, thread-parallel `optimize` |
| `conformance` | no | Exports the storage conformance suite for out-of-tree backends |


Implemented so far.
## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
