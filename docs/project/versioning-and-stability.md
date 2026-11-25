# Versioning and stability

## What a version number means

All workspace crates share one version, declared by internal dependencies
(e.g. `atune_core = { path = …, version = "0.1.0" }`). The Python wheel uses
the same tree and version.

The numbers follow cargo's reading of semantic versioning, which before 1.0 is
stricter than people expect:

| Change | Before 1.0 | After 1.0 |
|---|---|---|
| Breaking API change | a **minor** bump — `0.1` → `0.2` | a major bump |
| New capability, nothing removed | a patch bump — `0.1.0` → `0.1.1` | a minor bump |
| Bug fix | a patch bump | a patch bump |

So while atune is `0.x`, **treat every minor bump as breaking**. A dependency
written as `atune = "0.1"` will not silently pick up `0.2`.

## What is stable today

The guarantees are narrower than a general API stability promise:

- **Plugin seams keep their shape, not their signatures:**
  {{ api("atune::Storage") }}, {{ api("atune::Sampler") }},
  {{ api("atune::Scheduler") }} and {{ api("atune::Objective") }} follow
  today's trait shape; out-of-tree storage backends are held to the
  [conformance suite](../extending/sampler.md).
- **Journal compatibility is versioned.** New journals use v7; the first
  value-bearing pruned terminal raises it atomically to v8. Readers
  refuse higher versions and open lower ones. Writable opens migrate v1–v5 to
  v7; existing v6 stays v6 until compaction or value-bearing pruning. Journals
  without that pruning keep v7 bytes; compaction bases retain v8 once raised,
  and snapshots with pruned values use v8 rather than v5. See the
  [journal reference](../reference/journal-format.md) and its golden.
- **Optuna's journal format** is a stable import/export target; see
  [Optuna interop](../howto/optuna-interop.md).
- **Determinism is a within-version promise** (see below).

## The surfaces, and what each one commits to

| Surface | What it is | Pre-1.0 expectation |
|---|---|---|
| `atune` (Rust facade) | The crate to depend on | The main API surface; outside the [pinned subset](#the-facade-subset-oniro-builds-on), anything may change with a minor bump |
| `atune_core` | The model layer and the four seams | Depend on it directly only when implementing a seam |
| `atune_derive` | `#[derive(Space)]` | Generated code names the facade, so the two travel together |
| `atune_cli` (binary `atune`) | The command-line tool | Flags and subcommands may change; the [CLI reference](../reference/cli.md) is generated from the code, so it cannot describe a flag that no longer exists |
| `atune` on PyPI | The Python package | Mirrors the facade's shape rather than its exact API |
| Cargo features | Part of the public API | Adding one is additive; removing or renaming one is breaking. The [feature reference](../reference/features.md) is generated from the manifests |
| The journal file | The on-disk study | Versioned, with the compatibility rule above |
| The SQLite schema | The `sqlite` backend's tables | Versioned (schema 8); a newer schema is refused, an older one migrates |
| The remote wire | `atune serve` and its clients | Versioned (wire 5, newline-delimited JSON, 64 MiB frames); incompatible transport changes bump the version, optional grammars negotiate overlapping capability versions |

SQLite schema 8 retains optional pruned-trial objective vectors in the existing
`trial_value` table. The v7-to-v8 migration updates the version stamps
without changing tables or rewriting trial data. A v7 build refuses a v8 file;
close older handles before upgrading. Values discarded by earlier builds cannot
be recovered by migration.

Remote atomic-import V2 retains optional pruned-trial objective vectors within
wire v5. New clients advertise the V1-to-V2 range; old servers ignore the additive
maximum and select V1, while new servers select V2 only when offered. V1-only
clients and servers retain V1 frames. Value-bearing pruned batches require V2
and fail with `Unsupported` before staging when it is unavailable. Lifecycle V4
retains its existing grammar: it refuses value-bearing pruned terminal writes
rather than lose the vector, and reports such an outbox's terminal as plain
`Pruned` on reads, since the trial keeps the vector.

## The facade subset Oniro builds on

Oniro, the sibling reinforcement-learning framework, tunes through a small part
of the Rust facade. That part is covered by the **Oniro facade contract, version 2**: the
paths below keep resolving under the named features, and the calls a downstream
crate makes with them keep compiling, for as long as version 2 is supported.
Version 2 of the Oniro facade contract recorded the breaking constructor migration; version 1 is kept
as a historical fixture.

The checked-in list `crates/atune/tests/fixtures/oniro-facade-v2.txt` names
every pinned path, one per line with the feature it needs. It covers the study
builder and handle, the objective and reporting context, the multi-seed
protocol, search spaces and the DSL parsers, the TPE, Random, and DEHB samplers
with the ASHA and PBT schedulers, storage (the journal under `system`, SQLite
under `sqlite`, and the opaque `StateBlob`), the subprocess executor and its
constants (`system`), the ask entry and trial attributes, and the PB2 scheduler
with the in-run population (`pb2`).

Within a version the contract only grows: a new pinned item, other than a
variant of one of the exhaustive enums below, or a signature that accepts more
than it did, is an ordinary change. Removing, renaming or
moving a pinned item, or changing it so that a call that compiled before no
longer does, is a breaking change to the contract and ships as a new version
beside the old one. Version 1 is preserved as a historical fixture; it does not
require the old API to keep resolving after the version 2 break.

Version 2 of the Oniro facade contract records the breaking API migration. It also removes the
first-party `atune::prelude` and `atune_core::prelude` modules; use explicit
imports from the facade root or the module that owns each item. The crate-root
and module re-exports remain available. Fallible storage and
reader constructors now use `try_new` names: `JournalStorage::{open,
with_options, open_read_only, open_read_only_with,
open_read_only_with_options}` map to `try_new`, `try_new_with_options`,
`try_new_read_only`, and `try_new_read_only_with_options`; `SqliteStorage`
replaces `open`, `with_options`, `open_read_only`, `open_read_only_with`,
`in_memory`, and `in_memory_with` with `try_new`, `try_new_with_options`,
`try_new_read_only`, `try_new_read_only_with_options`, `try_new_in_memory`,
and `try_new_in_memory_with_options`. `RemoteStorage::connect` becomes
`try_new`; `connect_observer` and its `connect_read_only` alias become the
single `try_new_with_observer` constructor; `serve_embedded` becomes
`try_new_embedded`. The role-selection helper remains private.
`StudyReader::load` is replaced by `StudyReader::try_new`.
`RestartMode::shrink_perturb` and `MedianPruner::percentile` are replaced by
`RestartMode::try_new_with_shrink_perturb` and
`MedianPruner::try_new_with_percentile`. GP fitting factories likewise changed:
`Gp::fit`, `fit_mle`, and `fit_map` are now `try_new`, `try_new_with_mle`, and
`try_new_with_map`; `TvGp::fit` and `fit_noisy` are now `try_new` and
`try_new_with_noise`. The affected search-space constructors also use fallible
`try_new` names. There are no compatibility shims for the old names.

Infallible static factories use `new` or descriptive `new_with_*` names:
`Budget::unbounded` and `Budget::trials` became `Budget::new` and
`Budget::new_with_trials`; `RetryPolicy::none` and `RetryPolicy::times` became
`RetryPolicy::new` and `RetryPolicy::new_with_max_retries`; `Mabc::ucb_default`
and `Mabc::ucb` became `Mabc::new` and `Mabc::new_with_ucb`; and
`Qmc::halton` became `Qmc::new_with_halton`. `SpaceSchema::empty` became
`SpaceSchema::new`. `Open::{log, linear, around, around_int}` became
`Open::{new_with_log, new_with_linear, new_with_around, new_with_around_int}`;
`TrialTemplate::fixed` and `TrialTemplate::fork` became
`TrialTemplate::new_with_fixed_params` and
`TrialTemplate::new_with_parent_and_mutation`. `MemStorage`'s `with_clock`
factory became `new_with_clock`. `Perturb::factors` became
`Perturb::new_with_factors`.

The remaining public named constructor changes are `Point::unconstrained` to
`Point::new_with_unconstrained`; `AshaPruner::from_ladder`,
`MedianPruner::variance_aware`, and `ReplicateFan::from_tune` to
`new_with_ladder`, `new_with_variance_aware`, and `new_with_tune`;
`OutboxEffectIntent::{resume, replacement}` and `OutboxPageRequest::defaults`
to `new_with_resume`, `new_with_replacement`, and `new_with_defaults`; and
`TrialMeta::derive` to `TrialMeta::new_with_study_seed`.

The redundant `from_parts` aliases on `FinalizationToken`,
`FinalizationObservation`, `TrialReservation`, `TrialOwnerToken`, and
`LeaseObservation` were removed; their existing `new` constructors remain.
`OutboxKey` now implements `From<TrialOwnerToken>` by forwarding to
`OutboxKey::from_token`, which remains available.

The DSL parser results are named records: `parse_named` returns
`NamedDistribution { name, distribution }`, `parse_growing` returns
`GrowingDistribution { distribution, open }`, and
`parse_schema_growing` plus `parse_schema_lines_growing` return
`GrowingSchema { schema, policy }`. These records are `#[non_exhaustive]`, so
downstream patterns must allow future fields. Evolving `Decision`, `Command`,
`SamplerChoice`, diagnosis `Rule`, and `IncumbentPoint` are also
`#[non_exhaustive]`; error types carry type-level `#[must_use]`. Poisoned
mutex contents are never inspected or repaired: calls that need the protected
state return typed errors, while cleanup skips inaccessible state. These are
the owner's one-time authorization for the breaking changes: Oniro must
migrate its source to the v2 paths before changing its pin to the v2 producer
revision. The next compatible minor release containing this break must be
`0.2.0`; this note does not change the current workspace version or authorize a
release.

The same v2 migration gives `ParamWrite` named `name`, `distribution`, and
`value` fields, while its serde representation stays the historical
three-element tuple. `Storage::write_params` remains tuple-based. The float and
integer options constructors accept `Scale` instead of `log: bool`; the
serialized `Distribution` variants still carry `log: bool`. `FencedMutation`
is `#[non_exhaustive]`, so downstream matches need a wildcard arm. Any future
mutation that an adapter cannot represent must return `Error::Unsupported`
before applying or sending it. External conversions that can encounter a
future variant are fallible with `TryFrom`. Current mutation wire variants
remain unchanged.

Protocol records and vocabularies declared in `storage::*` intentionally support
literal construction and exhaustive matching by backend authors. A future field or
variant change requires a coordinated migration of every in-tree backend,
wire conversion, conformance suite and affected consumer contract, with an
explicit downstream migration handoff before a consumer changes its producer
pin. This policy covers the storage API, snapshot, lifecycle, import, outbox
and finalization records; it does not make their fields immutable or permit
unversioned serialized changes. Evolving algorithm choices and model/report
outputs use `#[non_exhaustive]` instead. In particular, shared trial model records
(`FrozenTrial`, `TrialRecord`, `TrialTemplate`, `TrialDelta`) use their public
constructors even when carried by a storage method. Diagnosis records provide
constructors for custom renderers and synthetic reports. Fixed scalar IDs, Boolean/geometry
vocabularies and statistical coefficient records retain their closed shapes.

The contract is narrower than it may look:

- It is still a pre-1.0 promise between two repositories with one owner, not
  the semantic-versioning guarantee 1.0 will make. Everything outside the list
  may change with a minor bump.
- Only the listed module paths are pinned. The crate-root aliases
  (`atune::Study`, `atune::Tpe`) are conveniences and may move; the facade and
  core preludes were removed as part of the version 2 Oniro facade contract migration.
- The pinned enums without `#[non_exhaustive]` (`Direction`, `TrialState`,
  `Distribution`, `ParamValue`, `Scale`, `Aggregate`, `Pairing`, `RestartMode`,
  `StudyLoadOutcome` and `pb2::Explore`) gain no variant and no
  `#[non_exhaustive]` within a version of the Oniro facade contract, since Oniro may match them
  exhaustively. A variant arrives only with a new version of the Oniro facade contract.
- The numbers a study produces are not pinned across versions: determinism stays
  a within-version promise, and the journal keeps its own format version.
- The environment-variable names the executor sets (`ATUNE_PARAM_<name>`,
  `ATUNE_TRIAL_NUMBER`, `ATUNE_SEED`, and the rest) and its default prune exit
  code, 42, are part of the contract. Its stdout protocol is the one described
  in [tune any program](../howto/tune-any-program.md).

The contract is checked, not just written down:
`crates/atune/tests/facade_contract.rs` resolves every pinned path at compile
time, requires the rendered list to equal the checked-in file byte for byte,
and drives each area end to end through those paths only, as a dependent crate
would.

Close v7 SQLite handles before upgrading. Version 7 clients refuse v8
databases. The migration updates only the version stamps and preserves
existing tables and rows. Version 8 stores pruned trials' objective vectors
in the existing `trial_value` table. Upgrading cannot recover previously
discarded values.

## Determinism is a within-version promise

With the same version, seed, closed search space and stateless sampler, studies
reproduce exactly across thread counts and Rust/Python. History-dependent
samplers, schedulers and open spaces have the narrower replayability contract in
[Determinism](../concepts/determinism.md); fixed-seed single-worker runs remain
fully reproducible.

This is **not** a cross-version promise: sampler improvements can change
suggestions and byte-for-byte outputs. Parity and journal goldens are
intentionally re-blessed; their diffs record the change. Pin the exact version
for later reproduction; a caret requirement is insufficient. Older builds do
not read an open space's growth policy: they sample its seed range despite
wider distributions in earlier trials, so growth stops rather than corrupting.

## Rust version

The workspace sets `rust-version = 1.92` and edition 2024, and every published
crate inherits it. An older toolchain refuses the build outright rather than
failing halfway through it. An MSRV increase is recorded in the
[changelog](changelog.md) as a breaking change, because for a consumer pinned to
an older toolchain it is one. The two unpublished GUI crates, `atune_gui` and
`atune_showcase`, declare `rust-version = 1.95` because egui and eframe 0.37
need it; they are not part of this promise.

## Python wheel support

Wheels use `abi3-py310` for GIL-enabled CPython 3.10 and newer. Free-threaded
CPython builds, including `cp314t`, are not shipped; raising the supported
floor is a breaking change.

## The publish order, and why it is not one command

The four published crates must go to crates.io **bottom-up**:

`atune_core` → `atune_derive` → `atune` → `atune_cli`

This is not a preference. The internal dependencies are `path` + `version`
entries, and a normal publish package resolves the version half against the
registry. Before the first release, an unpatched `cargo package -p atune` fails
with:

`no matching package named atune_core found … location searched: crates.io index`

The push gate runs a fast package include/exclude check. The dispatch-only
release-staging rehearsal packages all four crates bottom-up with temporary
same-workspace patches and verifies each archive; authorization and artifact
handling are in [Staging, authorization, and rollback](#staging-authorization-and-rollback).

`atune_bench`, `atune_gui`, `atune_dev`, `atune_showcase` and
`atune_plugin_example` are `publish = false` and are never released. They are
internal tooling, a demo and a compile-checked example; their Rust API reference
is published on this site rather than on `docs.rs`, because they will never
appear there.

## Staging, authorization, and rollback

Release automation stops at a manual, read-only rehearsal. One staging run must
build supported crates, wheel, sdist and docs from one commit; consume each in
an isolated environment; run dependency policy; and retain a sorted manifest,
SHA-256 sums, standard SBOM and available hosted provenance. A green run is
review evidence, not publication permission.

A maintainer must review the evidence, protect the release identity or signing
mechanism, and authorize exact versions and destinations. Staging has no
registry credentials, signing keys, Pages mutation, yanks or PyPI uploads. Never
publish from a dirty worktree or rebuild reviewed artifacts.

If publication fails partway, stop and leave remaining destinations untouched.
For an unsafe published artifact, use the registry's withdrawal mechanism
(e.g. crates.io yank), publish a corrected version rather than replace
immutable bytes, and move docs aliases only after staging passes. Retain PyPI
and crates.io receipts, provenance, signatures and incident decisions. Rollback
rehearsal uses disposable indexes and aliases only; it never writes a public
registry or production docs target.

## Documentation versions

Each stable release moves `/latest/` and retains an immutable `/<version>/`
snapshot; the docs workflow builds `/dev/` from the default branch.

## Where to go next

| If you want to | Go to |
|---|---|
| What changed, release by release | [Changelog](changelog.md) |
| To contribute, and the gates a change must pass | [Contributing](contributing.md) |
| What determinism actually guarantees | [Determinism](../concepts/determinism.md) |
| Which feature carries which algorithm | [Feature reference](../reference/features.md) |
| To report a vulnerability | [GitHub security advisories](https://github.com/AndrejOrsula/atune/security/advisories/new) |
