# `atune_core`

Model, extension traits, and lightweight algorithms for
[`atune`](https://crates.io/crates/atune). Most users should use `atune`;
choose `atune_core` to build a storage backend, sampler, or scheduler.

## What this crate contains

- Search spaces and growing ranges; trial lifecycle; ask/tell, budgets,
  retries, and parallel `optimize`.
- Lightweight samplers and schedulers; memory and journal storage; storage
  conformance tests for backend authors.
- Multi-objective and multi-seed studies, checkpoints, subprocesses, online
  tuning, lineage, recipes, and resource accounting.

The generated [catalog](https://andrejorsula.github.io/atune/latest/reference/catalog/)
lists the public types and summaries.

## Callback admission

Finalization callbacks may run at least once. Keep them short and make external
effects idempotent. See the
[resume and fail-closed guidance](../../docs/howto/resume-and-scale.md).

Writable loads normally drain pending finalization. If another live claim owns
it, recovery is deferred, sampling waits for release, and the next `ask`
retries it. Without `system`, a claim at load time refuses the load.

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
