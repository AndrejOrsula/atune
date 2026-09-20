# `atune_core`

The mandatory, dependency-light core of [`atune`](https://github.com/AndrejOrsula/atune):
the domain model (studies, trials, search spaces), the four plugin seams
(`Storage`, `Sampler`, `Scheduler`, `Objective`), and every built-in
implementation of them that needs no numerical or database dependency. Its whole
graph is `rand`, `rand_chacha`, `serde`, `serde_json`, `thiserror`, `tracing` — and, on
Unix under the `system` feature, `rustix`.

Most users should depend on the [`atune`](https://crates.io/crates/atune) facade
instead of this crate directly: the facade curates this surface, owns the
feature wiring, and is where the optional heavier-dependency algorithms attach.
Depend on `atune_core` directly when you are *implementing* a seam — a storage
backend, a sampler, a scheduler — and want the smallest possible dependency.

## What this crate contains

- **The model** — errors, ids, the seed-derivation scheme, injected clocks, the
  value/distribution/transform layer, search-space schemas (the string DSL and
  the `Space` trait `#[derive(Space)]` implements — including the **open**
  half: `space::growth`'s `Open`/`Sides`/`SpacePolicy` declarations, the
  pressure measurement, and the deterministic growth replay that widens a
  declared-open bound while a study runs), the trial life cycle, and the
  ask/tell study loop with budgets, retries and thread-parallel `optimize`.
- **Samplers** — `Random` and `Grid` (stateless), `Qmc` (Sobol), `Tpe`, `Dehb`
  and `Nsga2`.
- **Schedulers** — `NopScheduler`, `MedianPruner` (with a variance-aware
  variant), `AshaPruner`, `HyperbandPruner`, `WilcoxonPruner`, the `Patient`
  decorator, `Pbt` and `FreezeThaw`. They prune, and they also **pause, resume
  and fork**: `Decision::Pause` and `Decision::Fork` are executed by the study
  loop, not merely declared.
- **Storage** — `MemStorage`, the append-only `JournalStorage`, and the
  backend-agnostic conformance suite every backend must pass.
- **Beyond one trial at a time** — multi-objective studies (`pareto`:
  dominance, non-dominated sorting, crowding distance, typed constraints,
  exact 2-D/3-D hypervolume), the multi-seed `SeedProtocol`, trial checkpoints,
  the subprocess executor, an in-loop `online` tuner, portable study/trial
  attributes (`attrs`), and the `telemetry` event/metric contract.

The full per-type list, with each type's own one-line summary, is the
[catalog](https://andrejorsula.github.io/atune/latest/reference/catalog/),
which is generated from the code.

This crate stays `wasm32-unknown-unknown`-green: everything that needs an
operating system — the system clock, thread-parallel `optimize`, the
filesystem-backed journal and the subprocess executor — sits behind the `system`
feature, which is on by default and off under `--no-default-features`. CI
compiles the crate for `wasm32-unknown-unknown` on every change.

## Callback admission

Finalization excludes concurrent calls into the same handle's sampler and
scheduler. Keep finalization callbacks and synchronous observers short; do not
synchronously join a worker that needs those seams. Same-thread reentry returns `Error::Backpressure`
immediately. With `system`, a previously admitted trial reaching a seam during
another thread's callback waits up to one second, then returns backpressure;
without `system`, callback contention returns immediately. A long callback can
therefore interrupt a concurrent objective. This is admission failure, not
permission to rerun an objective or report with already-persisted effects.

## Features

| Feature | Default | Meaning |
|---|---|---|
| `system` | yes | OS facilities: the system clock, thread-parallel `optimize`, the filesystem-backed journal and the subprocess executor |
| `conformance` | no | Exports the storage conformance suite for out-of-tree backends |

Those two are the whole list. What each one pulls into a dependency graph is on
the [feature reference](https://andrejorsula.github.io/atune/latest/reference/features/),
which is generated from the manifests and so cannot drift from them.


**Pre-release.** No version has been published to crates.io and no API is
stable; a minor bump before 1.0 may break any of it. The guide, the API
reference and the changelog live in the
[atune repository](https://github.com/AndrejOrsula/atune).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
