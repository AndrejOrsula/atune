# `atune_core`

The dependency-light core of [`atune`](https://crates.io/crates/atune): the
study, trial, and search-space model; the `Storage`, `Sampler`, `Scheduler`, and
`Objective` extension seams; and lightweight built-ins. Most users should use
the [`atune` facade](https://crates.io/crates/atune), which owns feature wiring
and optional algorithms. Depend on `atune_core` to implement a backend,
sampler, or scheduler.

## What this crate contains

- Search spaces, distributions, open-bound growth, trial lifecycle, and the
  ask/tell study loop with budgets, retries, and parallel `optimize`.
- Lightweight samplers and schedulers; in-memory and journal storage; the
  storage conformance suite for backend authors.
- Multi-objective and multi-seed studies, checkpoints, subprocess execution,
  online tuning, lineage, recipe replay, and resource accounting.

The generated [catalog](https://andrejorsula.github.io/atune/latest/reference/catalog/)
lists the public types and summaries.

## Callback admission

Finalization callbacks may run at least once. Keep them short and make external
effects idempotent. See the
[resume and fail-closed guidance](../../docs/howto/resume-and-scale.md).

Writable loads normally drain pending finalization. If another live claim
owner is found, recovery is deferred and the next `ask` retries it; sampling
waits until the claim is released. Without `system`, a claim present at load
still refuses the load.

## Features

| Feature | Default | Meaning |
|---|---|---|
| `system` | yes | OS clock, parallel `optimize`, journal storage, and subprocess execution |
| `conformance` | no | Exposes the storage conformance suite for backend authors |

Disable default features for `wasm32-unknown-unknown`; CI checks this target.
See the generated
[feature reference](https://andrejorsula.github.io/atune/latest/reference/features/)
for dependency effects.

## Compatibility

Pre-release; APIs may change before 1.0. See the
[versioning and stability guide](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/).

## License

Choose [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT](https://opensource.org/license/mit).
