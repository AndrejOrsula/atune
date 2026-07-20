# `atune_core`

The mandatory, dependency-light core of [`atune`](https://github.com/AndrejOrsula/atune):
the domain model (studies, trials, search spaces), the four plugin seams
(`Storage`, `Sampler`, `Scheduler`, `Objective`), the in-memory storage backend
and the built-in stateless samplers.

Most users should depend on the [`atune`](https://crates.io/crates/atune) facade
instead of this crate directly: the facade curates this surface, owns the
feature wiring, and is where the optional heavier-dependency algorithms attach.
Depend on `atune_core` directly when you are *implementing* a seam — a storage
backend, a sampler, a scheduler — and want the smallest possible dependency.

## Implemented so far

Implemented so far: errors, ids, the seed-derivation scheme, injected
clocks, the value/distribution/transform layer, search-space schemas, the trial
life cycle, `MemStorage` plus the backend-agnostic conformance suite, the
`Random` and `Grid` samplers, `NopScheduler`, and the ask/tell study loop with
budgets, retries and thread-parallel `optimize`.

Not implemented yet: TPE and the other nontrivial samplers, journal storage, real
schedulers (ASHA, median, PBT), and pause/fork execution.

This crate stays `wasm32-unknown-unknown`-green: everything that needs an
operating system (the system clock, thread-parallel `optimize`, and later
filesystem-backed storage) sits behind the `system` feature, which is on by
default and off under `--no-default-features`.

## Features

| Feature | Default | Meaning |
|---|---|---|
| `system` | yes | OS facilities: system clock, thread-parallel `optimize` |
| `conformance` | no | Exports the storage conformance suite for out-of-tree backends |



## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
