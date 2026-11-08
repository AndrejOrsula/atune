# `atune_core`

The mandatory, dependency-light core of [`atune`](https://github.com/AndrejOrsula/atune):
the domain model (studies, trials, search spaces), the four plugin seams
(`Storage`, `Sampler`, `Scheduler`, `Objective`), and every built-in
implementation of them that needs no linear-algebra or database dependency. Its direct
dependencies are `libm` (the FDLIBM `erf`/`erfc` behind the shared standard-normal
functions), `rand`, `rand_chacha`, `serde`, `serde_json`, `thiserror`, `tracing` — and, on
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
- **The lightweight samplers, the schedulers, and the in-memory and journal
  storage**, plus the conformance suite every backend must pass. Schedulers
  prune and also pause, resume, fork, and restart; the study loop executes
  those decisions and records each child's fork provenance, from which a
  trial's lineage and replayable recipe are rebuilt. Final-stage estimands
  evaluate a trial's latest checkpoint or replay its recipe under the test
  seeds, and the resource ledger reports what each trial trained.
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

Finalization admission, recovery fencing, callback timing, and at-least-once
effects follow the [resume and fail-closed guidance](../../docs/howto/resume-and-scale.md).
Keep callbacks short and external effects idempotent.

A writable load normally drains pending finalization outboxes before returning.
When recovery confirms another live claim owner, load can return with recovery
deferred. The handle's next `ask` retries recovery and restores the stored sampler
and scheduler state before sampling; it reports backpressure while that owner
still holds the claim. Without `system`, a claim held at the first observation
still refuses the load.

## Features

| Feature | Default | Meaning |
|---|---|---|
| `system` | yes | OS facilities: the system clock, thread-parallel `optimize`, the filesystem-backed journal and the subprocess executor |
| `conformance` | no | Exports the storage conformance suite for out-of-tree backends |

Those two are the whole list. What each one pulls into a dependency graph is on
the [feature reference](https://andrejorsula.github.io/atune/latest/reference/features/),
which is generated from the manifests and so cannot drift from them.

## Compatibility

Pre-release; APIs may change before 1.0. See the
[versioning and stability guide](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/AndrejOrsula/atune/blob/main/LICENSE-MIT) at your option.
