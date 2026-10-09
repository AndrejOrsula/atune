# Versioning and stability

!!! warning "Nothing is published"
    No version of atune exists on crates.io or PyPI. Every manifest in the
    repository reads `0.1.0`, and that number describes the tree, not a release.
    This page therefore states what a version number *will* mean and what is
    true today, and marks which is which.

## What a version number means

Every crate in the workspace carries the same version, and the internal
dependencies declare it (`atune_core = { path = …, version = "0.1.0" }`). A release is therefore all of them at one number, not four
independently versioned crates. The Python wheel is built from the same tree and
carries the same version.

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

Almost nothing. Apart from the one declared facade subset in the next section,
no API is frozen, and the pre-1.0 period exists precisely so that the seams can
still move. What *is* already guaranteed is narrower and more useful than a
stability promise:

- **The four plugin seams are frozen in shape**, not in signature: a
  {{ api("atune::Storage") }}, {{ api("atune::Sampler") }},
  {{ api("atune::Scheduler") }} or {{ api("atune::Objective") }} implemented
  against today's traits is the shape they will keep, and the storage
  conformance suite is what an out-of-tree backend is held to. See
  [Extending](../extending/sampler.md).
- **The on-disk journal has a version field and a compatibility rule.** This
  build writes format version 5; a reader refuses a journal whose header names a
  *higher* version rather than guessing at it, and still opens a lower one. The
  format is documented field by field on the
  [journal reference](../reference/journal-format.md) and pinned by a committed
  golden file.
- **Optuna's journal format is a stable import and export target**, because
  Optuna itself guarantees it. See [Optuna interop](../howto/optuna-interop.md).
- **Determinism is asserted, within a version.** See the section below, which is
  the one stability question that bites people who record results.

## The facade subset Oniro builds on

Oniro, the sibling reinforcement-learning framework, tunes through a small part
of the Rust facade. That part is covered by the **Oniro facade contract, version 1**: the
paths below keep resolving under the named features, and the calls a downstream
crate makes with them keep compiling, for as long as version 1 is supported.

| Area | Pinned facade paths | Feature |
|---|---|---|
| Study builder and handle | `atune::study::Study` (`builder`, `id`, `optimize`, `optimize_with`, `reevaluate`, `reevaluate_with`, `best_trial`, `trial_count`, `trial_fan`, `trial_checkpoints`, `latest_checkpoint`); `StudyBuilder` (`parallelism`, `budget`, `storage`, `sampler`, `scheduler`, `seed_protocol`, `create`, `load`); `StudyConfig` (`new`, `with_seed`, `with_directions`, `with_space`, `with_seed_protocol`); `Budget::trials`; `Direction` (`Minimize`, `Maximize`); `FinalReport`; `atune::id::StudyId`; `atune::trial::{FrozenTrial, TrialMeta, TrialState}` (`Complete`, `Pruned`, `Failed`); `atune::Error` | none |
| Objective and reporting | `atune::objective::Objective`; `Outcome` (`new`); `TrialCtx` (`suggest`, `suggest_declared`, `report`, `record_checkpoint`, `parent_checkpoint`, `parent_step`, `replicate_seed`, `replicate_index`, `meta`) | none |
| Multi-seed protocol | `atune::seed_protocol::SeedProtocol` (`new`, `with_tune_seeds`, `with_test_seeds`, `with_pairing`, `with_aggregate`); `Pairing` (`Paired`, `Independent`); `Aggregate` (`Mean`, `Median`, `Iqm`, `MeanMinusStd`); `ReplicateFan` | none |
| Search spaces | `atune::space::{SpaceSchema, Distribution, ParamValue}`, `ParamValue::as_f64`; `atune::space::dsl::{parse, parse_schema}` | none |
| Samplers and schedulers | `atune::sampler::{Sampler, Tpe}` (`Tpe::new`); `atune::scheduler::{Scheduler, AshaPruner, Pbt}` (`AshaPruner::new`, `Pbt::new`, `with_bottom_fraction`, `with_top_fraction`) | none |
| Storage | `atune::storage::Storage`; `atune::open_storage` | none |
| | `atune::storage::JournalStorage::open` | `system` |
| | `atune::storage::SqliteStorage::open` | `sqlite` |
| Subprocess executor | `atune::exec::Subprocess` (`new`, `timeout`, `prune_exit_code`, `export_params`, `env`, `deadline_env`, `working_dir`, `run`, and its `Objective` implementation); `CommandTemplate::new`; the constants `DEFAULT_PARAM_PREFIX`, `ENV_STUDY`, `ENV_TRIAL`, `ENV_TRIAL_NUMBER`, `ENV_SEED`, `ENV_CHECKPOINT` and `PRUNE_EXIT_CODE` | `system` |

Within version 1 the contract only grows: a new pinned item, or a signature
that accepts more than it did, is an ordinary change. Removing, renaming or
moving a pinned item, or changing it so that a call that compiled before no
longer does, is a breaking change to the contract. It ships as version 2 *next
to* version 1, with the old path kept, deprecated, until Oniro has migrated.

The contract is narrower than it may look:

- It is still a pre-1.0 promise between two repositories with one owner, not
  the semantic-versioning guarantee 1.0 will make. Everything outside the table
  may change with a minor bump.
- Only the module paths above are pinned. The crate-root and prelude aliases
  (`atune::Study`, `atune::Tpe`, `use atune::prelude::*`) are conveniences and
  may move.
- Pinned enums can grow variants within version 1; match on them with a
  wildcard arm.
- The numbers a study produces are not pinned across versions: determinism stays
  a within-version promise, and the journal keeps its own format version.
- The environment-variable names the executor sets (`ATUNE_PARAM_<name>`,
  `ATUNE_TRIAL_NUMBER`, `ATUNE_SEED`, and the rest) and its default prune exit
  code, 42, are part of the contract. Its stdout protocol is the one described
  in [tune any program](../howto/tune-any-program.md).

The contract is checked, not just written down. `crates/atune/tests/facade_contract.rs`
resolves every pinned path at compile time and renders the list, which must
equal the checked-in `crates/atune/tests/fixtures/oniro-facade-v1.txt` byte for
byte. The same file drives each area end to end through these paths only, as a
dependent crate would: an in-memory study under ASHA, PBT and a multi-seed fan;
a journal study and an SQLite study that are reopened by spec string and
resumed; and a subprocess objective on a journal. The SQLite case needs
`--features sqlite`, and the subprocess case runs only on Unix.

## Determinism is a within-version promise

Given the same version, seed, closed search space, and stateless sampler, a
study reproduces exactly across thread counts and across the Rust and Python
surfaces. History-dependent samplers, schedulers, and open search spaces have
the narrower replayability contract described in
[Determinism](../concepts/determinism.md); a fixed-seed single-worker run remains
fully reproducible.

Across versions it is deliberately **not** a promise. Improving a sampler changes
which configuration it suggests, so the byte-for-byte outputs change with it; the
repository's parity and journal goldens are re-blessed on purpose when that
happens, and the diff is the record of the change. If a result has to be
reproducible later, pin the exact version that produced it — a caret requirement
is not enough.

An open search space stores its growth policy in the study. A build that
predates open search spaces does not read that policy: it samples the declared
seed range while earlier trials recorded wider distributions. The compatibility
check accepts that bound drift, so such a study degrades — growth stops — rather
than corrupting.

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

Two details of the Python surface that are deliberate and will not surprise you
twice:

- **Sampler `seed=` arguments raise.** They exist in the signature for
  familiarity with Optuna's spelling, and passing one is answered with a message
  pointing at `create_study(seed=…)`, because determinism belongs to the study
  seed. Keeping the keyword and rejecting its value is the loud version of a
  divergence; accepting and ignoring it would be a silent one.
- **The wheels are `abi3-py310` for GIL-enabled CPython**, so one wheel per
  platform serves every GIL-enabled CPython from 3.10 upward. Free-threaded
  builds, including `cp314t`, are not shipped. Raising that floor is a breaking
  change for whoever is below it.

## Rust version

The workspace sets `rust-version = 1.92` and edition 2024. An older toolchain
refuses the build outright rather than failing halfway through it. An MSRV
increase is recorded in the [changelog](changelog.md) as a breaking change,
because for a consumer pinned to an older toolchain it is one.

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


## Staging, authorization, and rollback

The repository's release automation stops at a manual, read-only staging
rehearsal. A staging run must build the supported crate, wheel, sdist, and
documentation artifacts from one commit; consume each build in an isolated
environment; run the current dependency-policy gate; and retain a sorted
manifest, SHA-256 sums, a standard SBOM, and available hosted provenance. A
successful workflow run is review evidence, not permission to publish.

Publication requires a maintainer to review that evidence, select and protect
the release identity or signing mechanism, and authorize the exact version and
destinations. Registry credentials, signing keys, GitHub Pages mutation, crate
yanks, and PyPI uploads are intentionally absent from the staging workflow.
Nothing should be published from a dirty worktree or from artifacts rebuilt
after the reviewed staging run.

If a problem is found before publication completes, stop and leave every
remaining destination untouched. If an already published artifact is unsafe,
the maintainer follows the registry's supported withdrawal mechanism (for
example, a crates.io yank), publishes a corrected version rather than replacing
immutable bytes, and moves documentation aliases only after the corrected
artifacts pass staging. PyPI and crates.io receipts, provenance, signatures,
and the incident decision are retained with the release evidence. The local
rollback rehearsal exercises only disposable indexes and aliases; it never
writes a public registry or production documentation target.

## Documentation versions

The site is versioned from the start: `/latest/` moves with each release, each
release also keeps an immutable `/0.1.0/`-style snapshot, and `/dev/` is built
from the repository's default branch when the documentation workflow publishes
it. Retrofitting that later would rewrite every published URL, so the
mechanism is in place before there is anything to publish with it.

## Where to go next

| If you want to | Go to |
|---|---|
| What changed, release by release | [Changelog](changelog.md) |
| To contribute, and the gates a change must pass | [Contributing](contributing.md) |
| What determinism actually guarantees | [Determinism](../concepts/determinism.md) |
| Which feature carries which algorithm | [Feature reference](../reference/features.md) |
| To report a vulnerability | [GitHub security advisories](https://github.com/AndrejOrsula/atune/security/advisories/new) |
