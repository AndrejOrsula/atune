# Versioning and stability

## Version numbers

All workspace crates and the Python wheel share one version. Cargo's semantic
versioning treats pre-1.0 changes differently:

| Change | Before 1.0 | After 1.0 |
|---|---|---|
| Breaking API change | A minor bump, such as `0.1` to `0.2` | A major bump |
| New capability without removing existing behavior | A patch bump | A minor bump |
| Bug fix | A patch bump | A patch bump |

While atune is `0.x`, every minor bump may break compatibility.

## Compatibility by component

| Component | Compatibility notes |
|---|---|
| Rust facade (`atune`) | Main library interface. Before 1.0, public APIs may change in a minor release. |
| Core model and plugin traits (`atune_core`) | Primarily for implementing samplers, schedulers, objectives, and storage backends. Trait changes may require plugin updates. |
| `#[derive(Space)]` (`atune_derive`) | Generated code targets the facade, so use matching crate versions. |
| CLI (`atune_cli`) | Flags and subcommands may change before 1.0; see the [CLI reference](../reference/cli.md). |
| Python package (`atune`) | Shares the Rust implementation and release version. See the [Python API](../api/python.md). |
| Cargo features | Part of the public API. Adding a feature is generally additive; removing or renaming one is breaking. See the [feature reference](../reference/features.md). |
| Journal files | Versioned on disk. Readers refuse formats newer than they support and migrate older formats when possible. |
| SQLite files | Versioned schema. Older schemas migrate forward; newer schemas are refused. |
| Remote protocol | Versioned newline-delimited JSON with a 64 MiB maximum frame. The built-in server uses plaintext TCP without authentication or TLS. |

New journals use v7. A value-bearing pruned trial upgrades the journal to v8;
existing v6 journals keep their format until compaction. SQLite uses schema v8.
See the [journal format](../reference/journal-format.md) and
[remote-storage guide](../howto/resume-and-scale.md).

Optional protocol capabilities are negotiated so clients and servers can keep
using an overlapping version. A feature that cannot be represented by the
negotiated version returns an error rather than silently losing data.

Close v7 SQLite handles before upgrading. Version 7 clients refuse v8
databases. The migration updates only the version stamps and preserves
existing tables and rows. Version 8 stores pruned trials' objective vectors
in the existing `trial_value` table. Upgrading cannot recover previously
discarded values.

## Determinism

With the same version, seed, closed search space, and stateless sampler,
studies reproduce across thread counts and Rust and Python. History-dependent
samplers, schedulers, and open spaces have narrower replayability guarantees;
see [Determinism](../concepts/determinism.md).

Across versions, sampler improvements can change suggestions and exact output.
Pin the version when reproducing a previous run.

## Supported toolchains

Published Rust crates use Rust 1.92 and edition 2024. The Python wheel supports
GIL-enabled CPython 3.10 and newer. The version-specific requirements are
listed in [Install](../tutorial/install.md).

## Where to go next

| If you want to | Go to |
|---|---|
| See user-facing changes | [Changelog](changelog.md) |
| Understand exact replay guarantees | [Determinism](../concepts/determinism.md) |
| Contribute a change | [Contributing](contributing.md) |
