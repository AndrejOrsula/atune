# Publish a plugin crate

Implement a sampler, scheduler, or storage backend in a crate against the public
traits. This page covers dependencies, manifest metadata, and registration.

Check [Install](../tutorial/install.md) for the current dependency options.

## Depend on the traits, not on the world

Choose between two crates based on what your plugin needs:

| Depend on | When | What it costs your users |
|---|---|---|
| `atune_core` | You need the traits and the model, which is the normal case for a sampler, a scheduler or a storage backend | Lightweight dependency surface; builds for `wasm32` without default features |
| `atune` (the facade) | You need something the facade owns — a backend behind an optional feature, or one of the heavier algorithms to build on | The facade's feature graph, resolved in your users' builds as well as yours |

CI checks `atune_core` for `wasm32` with default features off. A plugin that
depends on core can preserve that property. A facade dependency adds its
selected features to the consumer's build.

Set `default-features = false` on an `atune_core` dependency, then opt into what
you need. This keeps operating-system code out of browser builds. Put other
OS-dependent or heavy dependencies behind your own cargo features, off by
default, such as clocks, filesystems, thread pools, or linear-algebra libraries.

If your crate also wants `#[derive(Space)]` for a struct-shaped search space, that
lives in `atune_derive`.

## What the manifest should say

Beyond the usual name, description and license:

- **`rust-version`.** atune's workspace uses **1.92** and edition **2024**. Declare
  at least the Rust version required by atune and your dependencies.
- **Keywords and categories.** Users find crates through registry search.
  atune uses `hyperparameter`,
  `optimization`, `tuning`, `hpo`, `search`.
- **docs.rs metadata, if you have items behind features.** The published crates here
  set `all-features = true` and pass `--cfg docsrs`, so every optional item appears
  on docs.rs carrying a badge that names the feature it needs. A plugin with an
  optional sampler wants the same treatment. Without it, docs.rs omits that item.
- **A version bound you can defend.** New trait capabilities arrive as
  **defaulted** methods. The sampler has five and the scheduler eight, and most
  built-ins use those defaults. A defaulted method preserves compatibility. A
  required method does not.
  [Versioning and stability](../project/versioning-and-stability.md) is where the
  promise itself is stated.

## What your documentation must say

Three claims a user cannot check from the outside, and every built-in states its
own:

- **Your determinism grade**, from
  [Write a sampler](sampler.md#say-which-determinism-grade-you-are), in the
  type's own documentation, not only in a README.
- **Which cargo features change behaviour**, and which of them are on by default.
- **For a storage backend, whether it passes the conformance suite** used by
  built-in backends ([Write a storage backend](storage.md)).

## How a user reaches your crate

After publishing both crates, add the plugin with `cargo add`; before then, use
a path or git dependency ([Install](../tutorial/install.md)). Pass it to the
study builder as `Arc<dyn Sampler>`, `Arc<dyn Scheduler>` or `Arc<dyn Storage>`.
There is no registry, plugin directory, or dynamic loading.

Compiled registration type-checks and versions a plugin like any dependency.
Plugins are a **Rust-side** extension mechanism: Python cannot select
a third-party sampler
([Write a sampler](sampler.md)), and CLI storage specs cannot name a
third-party backend ([Write a storage backend](storage.md)).

## Where to go next

| If you want to | Go to |
|---|---|
| Implement a sampler | [Write a sampler](sampler.md) |
| Implement a scheduler | [Write a scheduler](scheduler.md) |
| Implement and validate a storage backend | [Write a storage backend](storage.md) |
| Control how a trial is evaluated | [Write an objective or an executor](objective-and-executor.md) |
| Know which feature carries what | [Feature reference](../reference/features.md) |
| Know what atune promises about breakage | [Versioning and stability](../project/versioning-and-stability.md) |
